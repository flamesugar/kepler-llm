// tests/test_kepler_cpp.cpp — CPU-only checks for include/kepler.hpp.
//
// No model and no GPU are needed: the test exercises the RAII wrappers on
// empty/broken handles, the error type, move semantics and sampler defaults.
#include "kepler.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

static int failures;

static void ok(bool cond, const char *what) {
    if (cond) {
        std::printf("ok   %s\n", what);
    } else {
        std::printf("FAIL %s\n", what);
        failures++;
    }
}

int main() {
    // Version and sampler defaults come straight from the public C API.
    ok(!kepler::version().empty(), "version is a non-empty string");
    ok(kepler_api_version() == KEPLER_API_VERSION, "api version matches header");

    kepler::SampleParams greedy = kepler::sample_params(0.0f);
    ok(greedy.temp == 0.0f, "sample_params honours the temperature");

    bool threw = false;
    // Device enumeration must not need a model or a context.
    ok(kepler::device_count() >= 0, "device_count does not fail");

    // An empty Model/Session is safe and cheap to construct.
    kepler::Model empty;
    ok(!empty, "default Model is empty");
    ok(empty.n_layer() == 0 && empty.n_ctx() == 0 && empty.n_vocab() == 0,
       "empty Model reports zero sizes");
    ok(!empty.on_gpu(), "empty Model is not on GPU");
    ok(empty.state_bytes() == 0, "empty Model reports zero state bytes");

    kepler::Session none;
    ok(!none, "default Session is empty");
    ok(none.n_ctx() == 0 && none.pos() == 0, "empty Session reports zero");
    ok(none.backend() == "none", "empty Session has no backend");
    none.cancel();
    none.set_timeout(25);
    ok(true, "cancel/set_timeout on an empty Session are no-ops");

    // Opening a session on an empty model must throw, not crash.
    threw = false;
    try {
        kepler::Session bad(empty);
    } catch (const kepler::Error &e) {
        threw = e.status == KL_EINVAL;
    }
    ok(threw, "Session on an empty Model throws KL_EINVAL");

    // A missing file must surface as kepler::Error with the path in the text.
    threw = false;
    std::string msg;
    try {
        kepler::Model missing("/nonexistent/kepler-test-no-such-model.gguf");
    } catch (const kepler::Error &e) {
        threw = e.status == KL_ENOENT;
        msg = e.what();
    }
    ok(threw, "missing model throws KL_ENOENT");
    ok(msg.find("/nonexistent/kepler-test-no-such-model.gguf") !=
           std::string::npos,
       "error message names the file");

    // Move construction/assignment must null the source and stay safe on
    // destruction (double free is the classic RAII bug).
    kepler::Model a;
    kepler::Model b(std::move(a));
    ok(!a && !b, "moved-from Model is empty");
    kepler::Model c;
    c = std::move(b);
    ok(!b && !c, "move assignment empties the source");

    kepler::Session s1, s2;
    s2 = std::move(s1);
    kepler::Session s3(std::move(s2));
    ok(!s1 && !s2 && !s3, "Session move semantics keep handles null");

    // reset() on an already-empty handle is a no-op, not an error.
    c.reset();
    s3.reset();
    ok(!c && !s3, "reset on empty handles is safe");

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_kepler_cpp: all checks passed\n");
    return 0;
}
