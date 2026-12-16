// kepler.hpp — RAII wrappers over the C API, header-only (C++17).
//
//   #include "kepler.hpp"
//
//   kepler::Model model("model.gguf");
//   kepler::Session s(model);
//   auto ids = s.encode("The capital of France is");
//   std::string out = s.generate(ids, kepler::sample_params(0.0f), 16);
//
// The wrappers are move-only: a Model owns one refcounted kl_model, a Session
// owns its kl_session. A Session keeps the underlying model alive through the
// C API's own refcount, so it may outlive the C++ Model object. Errors are
// thrown as kepler::Error with the kl_status code attached.
#ifndef KEPLER_HPP
#define KEPLER_HPP

#include "kepler.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kepler {

// The C structs stay in the global namespace; expose them here as well so
// callers can write kepler::SampleParams if they prefer.
using ::SampleParams;

class Error : public std::runtime_error {
public:
    Error(kl_status code, const std::string &msg)
        : std::runtime_error(msg), status(code) {}
    kl_status status;
};

inline void check(kl_status rc, const kl_error &err, const char *what) {
    if (rc == KL_OK) return;
    std::string msg = err.msg[0] ? err.msg : "unknown error";
    throw Error(rc, std::string(what) + ": " + msg);
}

// Default sampler parameters, optionally with a temperature.
inline SampleParams sample_params(float temp = 0.8f) {
    SampleParams p;
    sp_defaults(&p);
    p.temp = temp;
    return p;
}

inline int device_count() { return kl_device_count(); }

inline kl_device_info device_info(int index) {
    kl_device_info d;
    std::memset(&d, 0, sizeof d);
    kl_error err;
    kl_error_init(&err);
    check(kl_device_query(index, &d, &err), err, "device query");
    return d;
}

// Scheduler-facing capabilities (block limits, driver, bandwidth, feature
// flags). See kl_device_caps() in kepler.h.
inline kl_caps device_caps(int index) {
    kl_caps c;
    std::memset(&c, 0, sizeof c);
    kl_error err;
    kl_error_init(&err);
    check(kl_device_caps(index, &c, &err), err, "device caps");
    return c;
}

inline std::string version() {
    const char *v = kepler_version();
    return v ? v : "";
}

class Model {
public:
    Model() = default;

    explicit Model(const std::string &path, const kl_model_opts *opts = nullptr) {
        kl_error err;
        kl_error_init(&err);
        if (kl_model_load(path.c_str(), opts, &m_, &err) != KL_OK)
            throw Error(static_cast<kl_status>(err.code), "load " + path + ": " +
                                      (err.msg[0] ? err.msg : "error"));
    }

    ~Model() { reset(); }
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    Model(Model &&other) noexcept : m_(other.m_) { other.m_ = nullptr; }
    Model &operator=(Model &&other) noexcept {
        if (this != &other) { reset(); m_ = other.m_; other.m_ = nullptr; }
        return *this;
    }

    kl_model *get() const { return m_; }
    explicit operator bool() const { return m_ != nullptr; }

    void reset() {
        if (m_) { kl_model_unref(m_); m_ = nullptr; }
    }

    int n_layer() const { return kl_model_n_layer(m_); }
    int n_ctx() const { return kl_model_n_ctx(m_); }
    int n_vocab() const { return kl_model_n_vocab(m_); }
    bool on_gpu() const { return kl_model_on_gpu(m_) != 0; }
    // Bytes a session with these options will need (KV, GDN/conv state,
    // scratch); 0 for an empty model.
    size_t state_bytes(const kl_session_opts *opts = nullptr) const {
        return m_ ? kl_model_state_bytes(m_, opts) : 0;
    }

private:
    kl_model *m_ = nullptr;
};

class Session {
public:
    Session() = default;

    explicit Session(const Model &model, const kl_session_opts *opts = nullptr) {
        if (!model.get()) throw Error(KL_EINVAL, "open session: empty model");
        kl_error err;
        kl_error_init(&err);
        if (kl_session_new(model.get(), opts, &s_, &err) != KL_OK)
            throw Error(static_cast<kl_status>(err.code), std::string("open session: ") +
                                      (err.msg[0] ? err.msg : "error"));
    }

    ~Session() { reset(); }
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;

    Session(Session &&other) noexcept : s_(other.s_) { other.s_ = nullptr; }
    Session &operator=(Session &&other) noexcept {
        if (this != &other) { reset(); s_ = other.s_; other.s_ = nullptr; }
        return *this;
    }

    kl_session *get() const { return s_; }
    explicit operator bool() const { return s_ != nullptr; }

    void reset() {
        if (s_) { kl_session_free(s_); s_ = nullptr; }
    }

    int n_ctx() const { return kl_session_n_ctx(s_); }
    int pos() const { return kl_session_pos(s_); }
    // "cpu", "cuda" or "hybrid" ("none" for an empty handle).
    std::string backend() const {
        const char *b = kl_session_backend(s_);
        return b ? b : "none";
    }

    void clear() { check(kl_session_reset(s_), kl_error{KL_OK, {}}, "reset"); }

    // Stop the next/current kl_generate() after the current token. Safe from
    // another thread or from inside the token callback; no-op when empty.
    void cancel() { kl_session_cancel(s_); }

    // Give up generate() (including time spent waiting for another session's
    // turn on the device) after timeout_ms; 0 disables the deadline.
    void set_timeout(int timeout_ms) { kl_session_set_timeout(s_, timeout_ms); }

    std::vector<int> encode(const std::string &text) const {
        int cap = (int)text.size() * 2 + 64;
        for (;;) {
            std::vector<int> ids((size_t)cap);
            int n = 0;
            kl_status rc = kl_encode(s_, text.c_str(), ids.data(), cap, &n);
            if (rc == KL_OK) { ids.resize((size_t)n); return ids; }
            if (rc != KL_ECTX || cap > (1 << 24))
                throw Error(rc, "encode failed");
            cap *= 2;
        }
    }

    void prefill(const std::vector<int> &ids) {
        if (kl_prefill(s_, ids.data(), (int)ids.size()) != KL_OK)
            throw Error(KL_ECTX, "prefill failed (context full or bad token)");
    }

    void feed(int token) {
        if (kl_feed(s_, token) != KL_OK)
            throw Error(KL_ECTX, "feed failed (context full or bad token)");
    }

    int sample(const SampleParams &p) {
        int token = -1;
        if (kl_sample(s_, &p, &token) != KL_OK)
            throw Error(KL_EIO, "sample failed");
        return token;
    }

    // Prefill `prompt` and run until EOS or max_tokens tokens.
    std::string generate(const std::vector<int> &prompt, const SampleParams &p,
                         int max_tokens = -1) {
        Sink sink;
        sink.max = max_tokens;
        kl_status rc = kl_generate(s_, prompt.data(), (int)prompt.size(), &p,
                                   &Session::sink, &sink);
        if (rc != KL_OK) throw Error(rc, "generate failed");
        return sink.out;
    }

private:
    struct Sink {
        std::string out;
        int count = 0;
        int max = -1;
    };

    static int sink(void *ud, int, const char *piece, int stop) {
        auto *s = static_cast<Sink *>(ud);
        if (piece) { s->out += piece; s->count++; }
        if (stop || (s->max >= 0 && s->count >= s->max)) return 1;
        return 0;
    }

    kl_session *s_ = nullptr;
};

} // namespace kepler

#endif // KEPLER_HPP
