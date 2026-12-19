#!/bin/sh
# install.sh prebuilt path: atomic replacement must work while an installed
# binary is still executing (the /update case, and re-running curl install
# with kepler/chat/serve alive). No network is used.
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d 2>/dev/null || mktemp -d -t kepler-install)
# Run a copy outside the checkout: install.sh builds the checkout itself when
# it sees a Makefile beside it, and this test exercises the prebuilt path.
installer="$tmp/install.sh"
cp "$root/install.sh" "$installer"
holder=
cleanup() {
    [ -z "$holder" ] || kill "$holder" 2>/dev/null || true
    [ -z "$holder" ] || wait "$holder" 2>/dev/null || true
    rm -rf "$tmp"
}
trap cleanup EXIT HUP INT TERM

fail() {
    printf 'test_install: %s\n' "$*" >&2
    exit 1
}

# Build a tiny release-shaped archive with relative bin/ symlinks.
make_archive() {
    tag=$1
    chat_src=$2
    out=$3
    base="$tmp/pack-$tag"
    rel="$base/kepler-llm-linux-x86_64"
    mkdir -p "$rel/bin" "$rel/lib/kepler-llm/bin" \
             "$rel/share/applications" "$rel/share/icons/hicolor/scalable/apps"
    cp "$chat_src" "$rel/lib/kepler-llm/bin/chat"
    chmod 755 "$rel/lib/kepler-llm/bin/chat"
    cat > "$rel/lib/kepler-llm/bin/kepler" <<EOF
#!/bin/sh
echo "kepler $tag"
EOF
    chmod 755 "$rel/lib/kepler-llm/bin/kepler"
    cat > "$rel/lib/kepler-llm/bin/serve" <<EOF
#!/bin/sh
echo "serve $tag"
EOF
    chmod 755 "$rel/lib/kepler-llm/bin/serve"
    ln -s ../lib/kepler-llm/bin/kepler "$rel/bin/kepler"
    ln -s ../lib/kepler-llm/bin/chat "$rel/bin/chat"
    ln -s ../lib/kepler-llm/bin/serve "$rel/bin/serve"
    printf '%s\n' "${tag#v}" > "$rel/VERSION"
    cat > "$rel/share/applications/kepler-chat.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Kepler Chat
Exec=kepler chat
Terminal=true
EOF
    tar czf "$out" -C "$base" kepler-llm-linux-x86_64
}

prefix="$tmp/prefix"
old_chat="$tmp/chat-old"
new_chat="$tmp/chat-new"
cp /bin/sh "$old_chat"
chmod 755 "$old_chat"
cat > "$new_chat" <<'EOF'
#!/bin/sh
echo "new chat"
EOF
chmod 755 "$new_chat"

make_archive v1.0.0 "$old_chat" "$tmp/v1.tar.gz"
KEPLER_TARBALL="$tmp/v1.tar.gz" KEPLER_VERSION=v1.0.0 KEPLER_PREBUILT=1 \
    PREFIX="$prefix" sh "$installer" >/dev/null

[ -L "$prefix/bin/kepler" ] || fail "archive symlink bin/kepler was not installed"
[ "$(readlink "$prefix/bin/kepler")" = "../lib/kepler-llm/bin/kepler" ] \
    || fail "archive symlink changed target"
grep -q "^Exec=$prefix/bin/kepler chat\$" \
    "$prefix/share/applications/kepler-chat.desktop" \
    || fail "desktop Exec was not pointed at the prefix binary"

# Keep the installed binary executing while replacing it. The trailing ":"
# prevents the shell from exec'ing its final command, so the process keeps
# the copied binary mapped.
"$prefix/lib/kepler-llm/bin/chat" -c 'sleep 60; :' &
holder=$!
i=0
while [ "$i" -lt 100 ]; do
    exe=$(readlink "/proc/$holder/exe" 2>/dev/null || true)
    [ "$exe" != "$prefix/lib/kepler-llm/bin/chat" ] || break
    i=$((i + 1))
    sleep 0.05
done
[ "$i" -lt 100 ] || fail "could not start the installed chat binary"
kill -0 "$holder" 2>/dev/null || fail "installed chat binary exited early"

# A stale obsolete desktop entry from an old version must disappear.
printf '[Desktop Entry]\n' > "$prefix/share/applications/kepler-settings.desktop"

make_archive v2.0.0 "$new_chat" "$tmp/v2.tar.gz"
KEPLER_TARBALL="$tmp/v2.tar.gz" KEPLER_VERSION=v2.0.0 KEPLER_PREBUILT=1 \
    PREFIX="$prefix" sh "$installer" >/dev/null \
    || fail "install failed while a copied binary was executing"

kill -0 "$holder" 2>/dev/null || fail "running process died during replacement"
cmp "$new_chat" "$prefix/lib/kepler-llm/bin/chat" \
    || fail "running binary was not replaced"
[ -L "$prefix/bin/chat" ] && [ "$(readlink "$prefix/bin/chat")" = "../lib/kepler-llm/bin/chat" ] \
    || fail "bin/chat symlink was damaged"
[ "$("$prefix/bin/kepler" --help)" = "kepler v2.0.0" ] \
    || fail "new kepler binary did not run through the symlink"
grep -q "^Exec=$prefix/bin/kepler chat\$" \
    "$prefix/share/applications/kepler-chat.desktop" \
    || fail "desktop Exec was not rewritten on update"
[ ! -e "$prefix/share/applications/kepler-settings.desktop" ] \
    || fail "obsolete settings desktop entry was not removed"
if find "$prefix" -name '.kepler-install.*' -print | grep -q .; then
    fail "staging directory was left behind"
fi

kill "$holder" 2>/dev/null || true
wait "$holder" 2>/dev/null || true
holder=

echo "test_install: all checks passed"
