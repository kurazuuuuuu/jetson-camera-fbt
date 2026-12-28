#!/bin/bash
# Everything that must pass before a PR. Used by CI, pre-push and Claude Code.
# On the Jetson with everything; elsewhere without the "jetson" feature, inside devbox.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

features=()
if [ ! -e /etc/nv_tegra_release ]; then
    features=(--no-default-features)
    if [ -z "${FBT_IN_DEVBOX:-}" ]; then
        FBT_IN_DEVBOX=1 exec devbox run -- bash scripts/check.sh
    fi
fi

failed=()
check() {
    local name=$1
    shift
    echo "== $name"
    "$@" || failed+=("$name")
}

# The real driver code in a fake vrserver, against the real sender.
driver_link() {
    local dir version host rc
    dir=$(mktemp -d) || return 1
    version=$(tr -d '[:space:]' < driver/VERSION)
    c++ -std=c++14 -O2 -Wall "-DFBT_VERSION=\"$version\"" -shared -fPIC driver/driver.cpp -o "$dir/driver_fbt.so" &&
        c++ -std=c++14 -O2 driver/test/mock_host.cpp -o "$dir/mock_host" -ldl -pthread || return 1
    # Head and hip standing still, for one second at 30 Hz; mock_host repeats it.
    for _ in {1..30}; do echo "0 1.6 2 0 1 2"; done > "$dir/track.txt"
    "$dir/mock_host" "$dir/driver_fbt.so" "$dir/track.txt" 6 0 > "$dir/log" 2>&1 &
    host=$!
    cargo test --release "${features[@]}" talks_to_the_driver -- --ignored
    rc=$?
    wait "$host" || rc=1
    grep -q '^device 1: [1-9]' "$dir/log" || { echo "the driver received no poses:"; cat "$dir/log"; rc=1; }
    rm -r "$dir"
    return $rc
}

check "cargo fmt" cargo fmt --check
if command -v shellcheck >/dev/null; then
    check "shellcheck" shellcheck -S warning run.sh driver/build.sh scripts/*.sh tools/engine/*.sh .githooks/* .claude/hooks/*.sh
fi
check "cargo test" cargo test --release "${features[@]}"
# Uses a fixed port, which a running tracker on the Jetson already has.
[ -e /etc/nv_tegra_release ] || check "driver link" driver_link

if [ ${#failed[@]} -gt 0 ]; then
    printf 'FAILED: %s\n' "${failed[@]}" >&2
    exit 1
fi
echo "all checks passed"
