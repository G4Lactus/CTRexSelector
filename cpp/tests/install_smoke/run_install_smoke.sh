#!/bin/bash
# =============================================================================
# Installs a build of the library into a scratch folder and builds consumers against it.
#
#   usage: cpp/tests/install_smoke/run_install_smoke.sh [build folder]    (default: cpp/build/release)
#   CTREX_SMOKE_CONSUMER_ARGS holds further CMake arguments of the consumer.
#
# The scratch folder and its logs stay in the temporary folder of the system.
# =============================================================================
set -euo pipefail

fail() {
    if [ -n "${2:-}" ]; then tail -n 40 "$2"; fi
    echo "FAIL: $1 (logs in $scratch)"
    exit 1
}

cpp_root="$(cd "$(dirname "$0")/../.." && pwd)"
build="${1:-$cpp_root/build/release}"
scratch="$(mktemp -d "${TMPDIR:-/tmp}/ctrex_install_smoke.XXXXXX")"
prefix="$scratch/prefix"
headers="$prefix/include/CTRexSelector"
# The consumer is compiled by the compiler of the library, so both have one C++ standard library
compiler="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")"

echo "== install: the headers lie in include/CTRexSelector and nowhere else"
cmake --install "$build" --prefix "$prefix" > "$scratch/install.log" 2>&1 || fail "install" "$scratch/install.log"
test "$(ls "$prefix/include")" = "CTRexSelector" || fail "include/ holds more than CTRexSelector"
for folder in cmetrics cml_methods ctrex_selector_methods ctsolvers cutils; do
    test -d "$headers/$folder" || fail "include/CTRexSelector/$folder is missing"
done
test -f "$prefix/share/doc/CTRexSelector/LICENSE" || fail "the license is missing"

echo "== a consumer finds the package and runs a selection"
# shellcheck disable=SC2086  # the extra arguments split on purpose
cmake -S "$cpp_root/tests/install_smoke" -B "$scratch/consumer" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER="$compiler" ${CTREX_SMOKE_CONSUMER_ARGS:-} \
    > "$scratch/consumer-configure.log" 2>&1 || fail "configure of the consumer" "$scratch/consumer-configure.log"
grep "Installed library" "$scratch/consumer-configure.log"
cmake --build "$scratch/consumer" --parallel 2 > "$scratch/consumer-build.log" 2>&1 \
    || fail "build of the consumer" "$scratch/consumer-build.log"
"$scratch/consumer/smoke" || fail "smoke"
"$scratch/consumer/smoke_ml" || fail "smoke_ml"

echo "== an optional find_package stays optional when a dependency is missing"
cmake -S "$cpp_root/tests/install_smoke/optional" -B "$scratch/optional" \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_CXX_COMPILER="$compiler" -DCMAKE_DISABLE_FIND_PACKAGE_Eigen3=ON \
    > "$scratch/optional.log" 2>&1 || fail "configure of the optional consumer" "$scratch/optional.log"
grep "Not found, as expected" "$scratch/optional.log"

echo "== a second install removes a header that is gone from the library"
touch "$headers/cutils/renamed_since.hpp"
cmake --install "$build" --prefix "$prefix" > "$scratch/install2.log" 2>&1 \
    || fail "second install" "$scratch/install2.log"
test ! -e "$headers/cutils/renamed_since.hpp" || fail "a stale header stayed"
test -f "$headers/cutils/version.hpp" || fail "the second install wrote no headers"

echo "== a folder of another origin is refused and kept"
mkdir -p "$scratch/foreign/include/CTRexSelector"
touch "$scratch/foreign/include/CTRexSelector/keep.h"
if cmake --install "$build" --prefix "$scratch/foreign" > "$scratch/foreign.log" 2>&1; then
    fail "the install into a folder of another origin was not refused"
fi
# CMake wraps its error text at a place that depends on the length of the path, so one word is searched
grep -q "CTRexSelector.install-stamp" "$scratch/foreign.log" || fail "another error" "$scratch/foreign.log"
test -f "$scratch/foreign/include/CTRexSelector/keep.h" || fail "a file of another origin was deleted"

echo "install smoke: ok"
