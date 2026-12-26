// Builds the native kernels into one code asset, `package:dianoia/kernels`,
// which the `@Native` functions of lib/src/native.dart and lib/src/gpu.dart
// bind to.
//
// * Apple (macOS, iOS): the C kernels (src/c) and the Metal layer
//   (src/metal), whose shader source is compiled when the GPU starts, so no
//   offline Metal compiler is needed.
// * Android: the C kernels, threaded with OpenMP, and the Vulkan layer
//   (src/vulkan), whose shaders arrive precompiled as SPIR-V word arrays
//   (src/vulkan/spirv, written by tool/compile_shaders.sh), so no glslc is
//   needed either.
// * Windows on x86-64: the C kernels in AVX2, threaded with the Windows
//   thread pool, and the same Vulkan layer, built with MSVC against the
//   Vulkan headers in src/vulkan/include; it opens vulkan-1.dll at run time.
//
// The kernels use arm64 NEON (sdot) or x86-64 AVX2, so other targets get no
// asset and the engine runs in Dart alone there.
//
// No FMA contraction anywhere: the float kernels stay comparable, bit for
// bit, with the Dart kernels and across chunkings.
import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

const _floatFlags = ['-ffp-contract=off', '-fno-fast-math'];

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) return;
    final code = input.config.code;
    final builder = switch ((code.targetOS, code.targetArchitecture)) {
      (OS.macOS || OS.iOS, Architecture.arm64) => CBuilder.library(
        name: 'dianoia_kernels',
        assetName: 'kernels',
        language: Language.objectiveC,
        sources: [
          'src/c/lab_native.c',
          'src/c/lab_sha256.c',
          'src/metal/lab_metal.m',
        ],
        frameworks: ['Foundation', 'Metal', 'Accelerate'],
        flags: [
          '-fobjc-arc',
          // Apple M1 and A14 are the first with the sdot instruction.
          code.targetOS == OS.macOS ? '-mcpu=apple-m1' : '-mcpu=apple-a14',
          ..._floatFlags,
        ],
        defines: {'ACCELERATE_NEW_LAPACK': null},
      ),
      (OS.android, Architecture.arm64) => CBuilder.library(
        name: 'dianoia_kernels',
        assetName: 'kernels',
        sources: [
          'src/c/lab_native.c',
          'src/c/lab_sha256.c',
          'src/vulkan/lab_vulkan.c',
        ],
        includes: ['src/vulkan/spirv'],
        // The NDK's CMake toolchain links libm by default; this builder does
        // not, and expf would stay unresolved.
        libraries: ['vulkan', 'log', 'm'],
        flags: [
          // The SHA-256 instructions are used only after asking the CPU
          // for them (lab_sha256.c).
          '-march=armv8.2-a+dotprod+sha2',
          ..._floatFlags,
          // OpenMP gives the C kernels their thread pool (dispatch_apply on
          // Apple), linked statically so nothing else ships.
          '-fopenmp',
          '-static-openmp',
        ],
      ),
      (OS.windows, Architecture.x64) => CBuilder.library(
        name: 'dianoia_kernels',
        assetName: 'kernels',
        sources: [
          'src/c/lab_native.c',
          'src/c/lab_sha256.c',
          'src/vulkan/lab_vulkan.c',
        ],
        includes: ['src/vulkan/spirv', 'src/vulkan/include'],
        flags: [
          '/arch:AVX2',
          // Since Visual Studio 2022, /fp:precise contracts nothing.
          '/fp:precise',
        ],
      ),
      _ => null,
    };
    if (builder == null) return;
    await builder.run(
      input: input,
      output: output,
      logger: Logger('')
        ..level = Level.ALL
        ..onRecord.listen((record) => print(record.message)),
    );
  });
}
