#!/bin/sh
# Install kepler-llm: a prebuilt archive when one is published, otherwise a
# build from source.
#
#   curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
#   PREFIX=/usr/local sh install.sh
#   KEPLER_PREBUILT=0 sh install.sh       # force a source build
#   KEPLER_TARBALL=./kepler-llm-linux-x86_64.tar.gz sh install.sh
#
# The prebuilt path needs only curl, tar and a Linux x86-64 system. The source
# path also needs gcc/clang, make and python3. The CUDA toolkit is never
# needed: only the installed NVIDIA driver (libcuda) is used at runtime.
set -eu

REPO=${KEPLER_REPO:-semenchikpaha/kepler-llm}
REF=${KEPLER_REF:-main}
PREFIX=${PREFIX:-"$HOME/.local"}
JOBS=${JOBS:-}
PREBUILT=${KEPLER_PREBUILT:-1}

say() { printf '%s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

tmp=$(mktemp -d 2>/dev/null || mktemp -d -t kepler-llm)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

# Copy the staged archive tree into dst. Existing files are replaced by
# rename(2) from a sibling staging directory, never opened for writing:
# a running kepler/chat/serve binary keeps its old inode instead of failing
# the whole install with ETXTBSY ("Text file busy"). The staging directory
# lives inside dst so every move stays on the same filesystem.
install_tree() {
    ist_src=$1
    ist_dst=$2
    ist_stage="$ist_dst/.kepler-install.$$"
    rm -rf "$ist_stage"
    mkdir -p "$ist_stage" || die "cannot create a staging directory in $ist_dst"
    if ! cp -a "$ist_src"/. "$ist_stage"/; then
        rm -rf "$ist_stage"
        die "cannot stage the archive for $ist_dst"
    fi

    if ! ( cd "$ist_stage" && find . -type d -print ) > "$tmp/install-dirs"; then
        rm -rf "$ist_stage"
        die "cannot list directories in the archive"
    fi
    while IFS= read -r ist_d; do
        mkdir -p "$ist_dst/$ist_d" || {
            rm -rf "$ist_stage"
            die "cannot create directories in $ist_dst"
        }
    done < "$tmp/install-dirs"

    if ! ( cd "$ist_stage" && find . \( -type f -o -type l \) -print ) > "$tmp/install-files"; then
        rm -rf "$ist_stage"
        die "cannot list files in the archive"
    fi
    while IFS= read -r ist_f; do
        ist_dir=${ist_f%/*}
        mkdir -p "$ist_dst/$ist_dir" || {
            rm -rf "$ist_stage"
            die "cannot create a directory in $ist_dst"
        }
        mv -f "$ist_stage/$ist_f" "$ist_dst/$ist_f" || {
            rm -rf "$ist_stage"
            die "cannot replace $ist_dst/$ist_f"
        }
    done < "$tmp/install-files"
    rm -rf "$ist_stage"
}

os=$(uname -s 2>/dev/null || echo unknown)
arch=$(uname -m 2>/dev/null || echo unknown)

latest_tag() {
    command -v curl >/dev/null 2>&1 || return 1
    curl -fsSL "https://github.com/$REPO/releases.atom" 2>/dev/null \
        | sed -n 's|.*/releases/tag/\([^"<]*\)".*|\1|p' | head -n 1
}

# Returns 0 after installing a published prebuilt archive into $PREFIX.
try_prebuilt() {
    [ "$PREBUILT" = 1 ] || return 1
    [ "$os" = Linux ] || return 1
    case "$arch" in
        x86_64|amd64) arch=x86_64 ;;
        *) say "No prebuilt archive for $arch; building from source."; return 1 ;;
    esac

    tag=${KEPLER_VERSION:-}
    if [ -z "$tag" ] && [ "$REF" != main ]; then tag=$REF; fi
    if [ -z "$tag" ]; then tag=$(latest_tag || true); fi
    if [ -z "$tag" ]; then
        say "No release found; building from source."
        return 1
    fi

    asset="kepler-llm-linux-$arch.tar.gz"
    base="https://github.com/$REPO/releases/download/$tag"
    pkg="$tmp/$asset"

    if [ -n "${KEPLER_TARBALL:-}" ]; then
        cp "$KEPLER_TARBALL" "$pkg" || return 1
        say "Installing prebuilt archive $KEPLER_TARBALL"
    else
        command -v curl >/dev/null 2>&1 || return 1
        command -v tar >/dev/null 2>&1 || return 1
        say "Downloading prebuilt release $tag ($arch)"
        if ! curl -fL --retry 2 --connect-timeout 20 -o "$pkg" "$base/$asset"; then
            say "Prebuilt archive is not available for $tag; building from source."
            return 1
        fi
        if curl -fsL --connect-timeout 20 -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" 2>/dev/null; then
            line=$(grep " $asset\$" "$tmp/SHA256SUMS" || true)
            [ -n "$line" ] || die "SHA256SUMS has no entry for $asset; refusing to install"
            if command -v sha256sum >/dev/null 2>&1; then
                ( cd "$tmp" && printf '%s\n' "$line" | sha256sum -c - >/dev/null ) \
                    || die "checksum mismatch for $asset; refusing to install"
            fi
        fi
    fi

    mkdir -p "$tmp/pre"
    tar xzf "$pkg" -C "$tmp/pre" || return 1
    pre="$tmp/pre/kepler-llm-linux-$arch"
    [ -x "$pre/bin/kepler" ] || { say "Unexpected archive layout; building from source."; return 1; }

    # Catch a wrong glibc/arch before touching $PREFIX. --help does not open
    # the GPU, so this works on machines without a driver too.
    if ! "$pre/bin/kepler" --help >/dev/null 2>&1; then
        say "The prebuilt binary does not run on this system; building from source."
        return 1
    fi

    mkdir -p "$PREFIX"
    install_tree "$pre" "$PREFIX"
    # The archive ships a PATH-based Exec= because the unpack location is not
    # known at build time. Point it at this prefix's binary now.
    d="$PREFIX/share/applications/kepler-chat.desktop"
    if [ -f "$d" ]; then
        sed "s|^Exec=kepler |Exec=$PREFIX/bin/kepler |" "$d" > "$d.tmp" \
            && mv "$d.tmp" "$d"
    fi
    rm -f "$PREFIX/share/applications/kepler-settings.desktop"
    command -v update-desktop-database >/dev/null 2>&1 \
        && update-desktop-database "$PREFIX/share/applications" >/dev/null 2>&1 || true
    return 0
}

need_build_tools() {
    command -v make >/dev/null 2>&1 || die "make is required (or set KEPLER_TARBALL to a prebuilt archive)"
    command -v cc >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1 \
        || die "a C compiler is required (or set KEPLER_TARBALL to a prebuilt archive)"
    command -v python3 >/dev/null 2>&1 \
        || die "python3 is required to generate the PTX kernels"
    if [ -z "$JOBS" ]; then
        if command -v nproc >/dev/null 2>&1; then JOBS=$(nproc); else JOBS=2; fi
    fi
}

# Source builds run on the target machine, so tune the non-dispatched code to
# its CPU. The AVX2/AVX-512 hot kernels are selected at runtime regardless;
# this only affects the baseline the rest of the engine is compiled with.
# Never used for the redistributable prebuilt archive. KEPLER_NATIVE=0 opts out.
pick_archflags() {
    [ "${KEPLER_NATIVE:-1}" = 1 ] || return 0
    cc_=${CC:-}
    if [ -z "$cc_" ]; then
        if command -v cc >/dev/null 2>&1; then cc_=cc
        elif command -v gcc >/dev/null 2>&1; then cc_=gcc
        else return 0; fi
    fi
    if "$cc_" -march=native -E -x c /dev/null >/dev/null 2>&1; then
        ARCHFLAGS="-march=native"
        export ARCHFLAGS
        say "Tuning code generation for this CPU (-march=native; KEPLER_NATIVE=0 disables)"
    fi
}

install_source() {
    need_build_tools
    pick_archflags
    if command -v git >/dev/null 2>&1; then
        say "Cloning https://github.com/$REPO.git ($REF)"
        git clone --depth 1 --branch "$REF" "https://github.com/$REPO.git" "$tmp/src" \
            || die "git clone failed; check the repository name and your network"
        src=$tmp/src
    else
        command -v curl >/dev/null 2>&1 || die "git or curl is required"
        if [ "$REF" = main ]; then
            url="https://github.com/$REPO/archive/refs/heads/main.tar.gz"
        else
            url="https://github.com/$REPO/archive/refs/tags/$REF.tar.gz"
        fi
        say "Downloading $url"
        curl -fsSL "$url" | tar xz -C "$tmp" \
            || die "download failed; check the repository name and your network"
        set -- "$tmp"/kepler-llm-*
        [ -d "$1" ] || die "unexpected archive layout"
        src=$1
    fi
    say "Building with -j$JOBS"
    make -C "$src" -j"$JOBS"
    say "Installing into $PREFIX"
    make -C "$src" install PREFIX="$PREFIX"
}

# If the script runs from a checkout, build that checkout (developer path).
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || true)
if [ -n "$script_dir" ] && [ -f "$script_dir/Makefile" ] && [ -f "$script_dir/src/qfmt.c" ]; then
    say "Building kepler-llm from $script_dir"
    need_build_tools
    pick_archflags
    make -C "$script_dir" -j"$JOBS"
    say "Installing into $PREFIX"
    make -C "$script_dir" install PREFIX="$PREFIX"
elif try_prebuilt; then
    :
else
    install_source
fi

say ""
say "Done. Make sure $PREFIX/bin is on your PATH, then try:"
say "  kepler pull qwen3.5-0.8b"
say "  kepler chat ~/models/Qwen3.5-0.8B-Q4_K_M.gguf"
say "  kepler doctor"
