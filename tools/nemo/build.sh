#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build the bridge from the same commit, patch and SM70 ABI as LLRunner.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
cache=$root/.cache/nemo
[[ $(realpath -m "$cache") == "$cache" ]] || exit 1
mkdir -p "$cache"
if [[ ${1:-} != --stage ]]; then
    exec "$root/.venv/bin/python" -B tools/nemo/build_env.py
fi

rev=1627b12b280fcb3b430fd5b5bcb256968f7df8e6
runner=$HOME/LLRunner
rt=$runner/.data/1cat/1CatRT/$rev-99f095b8c67f
echo "99f095b8c67f8217bb22ee69f6a82979ed4e7ff175891c13224b971b478914a1  $rt/исправление.patch" | sha256sum --check
echo "83446c2d5b2736dfab8c8238719ab4129e42618e86f9eaa29a06cf981dcffbd4  $rt/lib/lib1cat_sm70.so" | sha256sum --check
exec 8>"$cache/build.lock"
flock -n -x 8
for dir in dist bin lib rust cargo target rustup; do
    [[ $(realpath -m "$cache/$dir") == "$cache/$dir" ]] || exit 1
    mkdir -p "$cache/$dir"
done
stage=$(mktemp -d "$cache/source-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
git -C "$runner/1CatRT" archive "$rev" crates LICENSE NOTICE csrc/sm70/include tools/llrunner/rust.sha256 | tar -xf - -C "$stage"
patch -s --batch -d "$stage" -p1 < "$rt/исправление.patch"
"$root/.venv/bin/python" -B tools/nemo/instrument.py "$stage"

export XDG_CACHE_HOME="$root/.cache" CARGO_HOME="$cache/cargo" CARGO_TARGET_DIR="$cache/target"
export RUSTUP_HOME="$cache/rustup" ONECAT_SM70_LIB_DIR="$rt/lib" PATH="$cache/rust/bin:/usr/bin:$PATH"
export CARGO_BUILD_JOBS=12 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2
if [[ ! -x $cache/rust/bin/rustc || ! -f $cache/rust/.complete ]]; then
    cd "$cache/dist"
    while read -r hash file; do
        if [[ ! -s $file.tar.xz ]]; then
            curl -fsSL --retry 2 --proto '=https' --proto-redir '=https' "https://static.rust-lang.org/dist/2026-04-16/$file.tar.xz" -o "$file.part"
            mv "$file.part" "$file.tar.xz"
        fi
        echo "$hash  $file.tar.xz" | sha256sum --check
        tar -xf "$file.tar.xz" -C "$stage"
        "$stage/$file/install.sh" --prefix="$cache/rust" --disable-ldconfig
    done < "$stage/tools/llrunner/rust.sha256"
    touch "$cache/rust/.complete"
fi
cd "$stage/crates"
cargo fetch --locked --target x86_64-unknown-linux-gnu
cargo build --offline --locked --release -p onecat-cli
install -m 700 "$rt/lib/lib1cat_sm70.so" "$stage/lib1cat_sm70.so"
install -m 700 "$cache/target/release/onecat" "$stage/onecat"
mv -f "$stage/lib1cat_sm70.so" "$cache/lib/"
mv -f "$stage/onecat" "$cache/bin/"
echo "Built $cache/bin/onecat"
