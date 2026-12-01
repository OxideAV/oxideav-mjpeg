#!/bin/sh
# Builds the crate and the minimal bare-metal user for one target and
# checks that the linked program holds no allocator and no
# floating-point support routine.
#
#   tests/baremetal/check.sh riscv32im-unknown-none-elf
#
# Needs the target (`rustup target add <target>`) and `llvm-tools`
# (`rustup component add llvm-tools`).
set -eu
target="$1"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"

# The library alone: on `target_os = "none"` it is `no_std`.
cargo build --manifest-path "$root/Cargo.toml" --no-default-features --lib --target "$target"

# A program that uses it.
cargo build --manifest-path "$here/Cargo.toml" --release --target "$target"
out="${CARGO_TARGET_DIR:-$here/target}/$target/release/stream-bare-metal"

host="$(rustc -vV | sed -n 's/^host: //p')"
tools="$(rustc --print sysroot)/lib/rustlib/$host/bin"
"$tools/llvm-size" "$out"
symbols="$("$tools/llvm-nm" -C "$out")"
# Soft-float routines (`__adddf3`, `__mulsf3`, `__fixdfsi`, `__floatsidf`,
# …), the float half of the compiler support library, any allocator
# entry point, anything from `alloc` or `std`.
bad="$(printf '%s\n' "$symbols" | grep -E '__[a-z]+[sdt]f[23]?\b|__fix[a-z]*[sdt]f|__float|compiler_builtins::float|__rust_alloc|__rust_dealloc|__rust_realloc|__rdl_|__rg_| alloc::| std::' || true)"
if [ -n "$bad" ]; then
    echo "unexpected symbols for $target:" >&2
    printf '%s\n' "$bad" >&2
    exit 1
fi
echo "$target: no allocator, no floating point"
