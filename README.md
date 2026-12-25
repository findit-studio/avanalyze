<div align="center">
<h1>avanalyze</h1>
</div>
<div align="center">

Apple Vision.framework keyframe analysis that builds detections into an output
vocabulary you name.

[<img alt="github" src="https://img.shields.io/badge/github-Findit--AI/avanalyze-8da0cb?style=for-the-badge&logo=Github" height="22">][Github-url]
[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-avanalyze-66c2a5?style=for-the-badge&labelColor=555555" height="20">][doc-url]
<img alt="license" src="https://img.shields.io/badge/License-Apache%202.0/MIT-blue.svg?style=for-the-badge" height="22">

</div>

## What it does

`avanalyze` wraps Apple's Vision.framework in a synchronous Rust API as **nine
entry points**, each owning exactly the Vision requests its own capability
needs, at pinned revisions — fixed, except the text request's, which its options
choose:

| Entry point | Requests | Produces |
|---|---|---|
| `VisionAnalyzer` | 8 | `Analysis` — classifications, human and animal subjects, both saliency passes, document segments, horizon, aesthetics |
| `TextRecognizer` | 1 | recognised text runs |
| `BarcodeDetector` | 1 | decoded barcodes |
| `FaceDetector` | 3 | one record per face: box, confidence, capture quality, roll/yaw/pitch, five keypoints |
| `FaceLandmarker` | 1 | all thirteen named landmark regions |
| `BodyPoser` | 2 | human 2-D and 3-D poses |
| `HandPoser` | 1 | hand poses |
| `AnimalPoser` | 1 | animal 2-D poses |
| `PersonMasker` | 2 | per-instance and whole-frame person masks |

Construct only what you use. A consumer that wants text builds a
`TextRecognizer`, names one output type, and loads exactly one Vision model —
no face, pose, or mask model is constructed, let alone run.

## Two doors

Every method above takes encoded JPEG bytes, and every one of them has a twin
that takes pixels you have already decoded — `analyze_keyframe_pixels`,
`recognize_pixels`, `detect_pixels`, and so on across all eleven:

```rust,ignore
use avanalyze::{AppleVisionFaceOptions, FaceDetector, PixelFormat, PixelPlane};

// `rgb` is packed 24-bit RGB a decoder already handed you.
let plane = PixelPlane::packed(rgb, width, height, PixelFormat::Rgb8)?;

let options = AppleVisionFaceOptions::new();
let faces = FaceDetector::new(&options)?.detect_pixels::<MyFace>(&plane, &options)?;
```

Use them if you hold decoded frames. The JPEG door makes you encode a picture
you already have so Vision can decode it again, and a pipeline running four of
these entry points over one frame pays for that round trip four times.

A `PixelPlane` is a borrowed slice plus `width`, `height`, `stride` and a
`PixelFormat` — `Rgb8`, `Rgba8`, `Bgra8` or `Gray8`. Construction is where the
geometry is settled: a zero dimension, a stride narrower than one row, an
extent past the engine's decoded-size ceiling, or a buffer shorter than the
geometry claims are refused there, so nothing downstream re-checks. The alpha
byte of the 32-bit formats says where the colour bytes sit and is never read.

Neither door replaces the other, and they differ in what you hand in and in
nothing else — same requests, same options, same ceilings, same degradation,
same output — because an entry point's two methods are one body reached two
ways. Detections agree across them to within the two decode paths' own
difference (a few thousandths of a normalized coordinate), not bit for bit.

## Text in the language it is written in

`TextRecognizer` builds its one request from `AppleVisionTextOptions`, and the
defaults read text in whatever language it is written in. Language detection is
on; Apple's own default — an English-only roster with detection off — reads a
Chinese or Japanese sign as Latin letters, or as nothing at all.

| Option | Default | What it does |
|---|---|---|
| `languages` | empty: Vision's own roster, English | `recognitionLanguages`, best first |
| `detect_language` | `true` | `automaticallyDetectsLanguage`; refused below revision 3, where it cannot act |
| `recognition_level` | `"accurate"` | `recognitionLevel`; `"fast"` reads Latin-script languages only |
| `language_correction` | `true` | `usesLanguageCorrection` |
| `custom_words` | empty | `customWords` |
| `min_text_height` | `0.0` | `minimumTextHeight`, a fraction of the image height |
| `revision` | `3` | the request revision |
| `min_confidence` | `0.0` | per call: drops a reading Vision scored below it |
| `min_text_len` | `1` | per call: drops a reading shorter than this many UTF-8 bytes |
| `max_candidates_per_observation` | `1` | per call: readings kept per text region, at most 10 |

The first seven are set on the request when the recognizer is built, and follow
the recognizer; the last three are read on every call. What the request cannot
be is refused by name, as `AnalyzeErrorKind::InvalidOptions`, when the
recognizer is built — not discovered later as a request that reads nothing: a
language tag the request does not list for its revision and level, a revision
this host does not implement, language detection where it cannot act, a
confidence or text height outside `0..=1`. The match on a language tag is
exact: Vision lists `ja-JP`, so a bare `ja` is refused, and the refusal names
the tags it would take.

```rust,ignore
use avanalyze::{AppleVisionTextOptions, TextRecognizer};

// The languages a library is in, best first.
let options =
  AppleVisionTextOptions::new().with_languages(["zh-Hans", "zh-Hant", "ja-JP", "en-US"]);
let runs = TextRecognizer::new(&options)?.recognize_pixels::<MyTextRun>(&plane, &options)?;
```

## What it does not do

It does not know what a keyframe *is*. The engine mints no identifiers, carries
no timestamp, reads no frame dimensions, and assembles no aggregate: an
`Analysis` is eight flat slots of detections and nothing else, and every other
entry point hands back a plain `Vec`. Composing those into whatever record you
store is your job, because you are the only one who knows the frame's identity.

It also has no opinion about what a detection is made of. Every output type is
yours:

```rust,ignore
use avanalyze::{AnalyzeOptions, Detections, VisionAnalyzer};

// A bundle marker naming the seven types the one-pass analyzer builds;
// each implements the matching trait (`BoundingBox`, `SubjectDetection`,
// `DocumentSegment`, …).
struct MyVocabulary;
impl Detections for MyVocabulary { /* … */ }

let options = AnalyzeOptions::new();
let analyzer = VisionAnalyzer::new(&options)?;
let analysis = analyzer.analyze_keyframe::<MyVocabulary>(&jpeg, &options)?;

for subject in analysis.human_subjects() { /* your type */ }
```

Every other entry point takes **one** type parameter — the type it builds — so
a single-capability consumer never names a bundle:

```rust,ignore
use avanalyze::{AppleVisionTextOptions, TextDetection, TextRecognizer};

struct MyTextRun { /* … */ }
impl TextDetection for MyTextRun { /* … */ }

let options = AppleVisionTextOptions::new();
let runs = TextRecognizer::new(&options)?.recognize::<MyTextRun>(&jpeg, &options)?;
```

Every seat on every constructor is a primitive — `f32`, `u32`, `usize`, `&str`,
`&[u8]`, tuples of those — or an engine-owned type (`Chirality`,
`HeightEstimation`, `FaceKeypoints`). No schema crate, no wire format, no
foreign type crosses the boundary, and `avanalyze` depends on none of them.

Faces come with the 76→5-point reduction — both eye centres, the nose tip, and
both mouth corners, in image-normalized coordinates and canonical alignment
order. What you crop, align, or embed with them is your business: the engine
produces geometry and never an identity.

### Proving your vocabulary fits

The traits carry signatures; the conventions they cannot express — the unit
square, the "nothing detected" sentinels, the winding order of document corners,
the argument order of the horizon — live in `avanalyze::conformance` as
assertions you run. They are per entry point, so you assert only what you use:

```rust,ignore
#[test]
fn my_vocabulary_fits_the_engine() {
  avanalyze::conformance::assert_contract::<MyVocabulary>();
  avanalyze::conformance::assert_text_accepts::<MyTextRun>();
  // …and, if your types validate their input:
  avanalyze::conformance::assert_refuses_invalid::<MyVocabulary>();
  avanalyze::conformance::assert_text_refusals::<MyTextRun>();
}
```

## Degradation

Failure is per detector, not per frame. A Vision request that raises — an
Objective-C exception, or a C++ one out of the CoreML stack underneath —
contributes an empty result while every other detector's results still land: an
empty slot inside `Analysis`, an empty `Vec` from an entry point of its own.
Individual detections are filtered before construction — non-finite geometry,
out-of-range confidences, degenerate boxes — and a refused detection is silently
absent; there is no "dropped" counter. An `Err` means no analysis happened at
all, which is a surface of exactly five kinds.

## Nothing Apple raises kills the process (with `panic = "unwind"`)

Every entry point's constructor returns a `Result`, and that is not ceremony.
Building a Vision request loads a model, and a model load is where Apple's stack
raises instead of returning: on a host whose Neural Engine is denied,
`VNDetectHumanBodyPose3DRequest`'s own initialiser raises `EspressoPlanFailure`
out of the ANE load, before any frame exists to blame.

A raise that crosses into Rust unguarded is not an error — it is the end of the
process. Rust's `catch_unwind` refuses foreign exceptions by aborting (`fatal
runtime error: Rust cannot catch foreign exceptions`), so an unguarded raise
takes the whole worker down at whichever `catch_unwind` it meets first, the test
harness's included.

So every path that can enter CoreML — the nine constructors, the image
preparation, each perform, each extraction — runs inside a barrier written in
Objective-C++, because catching BOTH worlds needs a translation unit that speaks
both: `objc2::exception::catch` is `@catch (id)` and deliberately lets C++
exceptions keep unwinding. What the barrier catches becomes
`AnalyzeErrorKind::Environment`, carrying the exception's own name and reason.
A Rust panic raised inside a guarded call is *not* caught: it is foreign to C++
exactly as an `NSException` is foreign to Rust, none of the barrier's clauses
names it, and it passes through to reach you as the panic it was.

One precondition, stated because it cannot be engineered away: this needs
`panic = "unwind"`, the default. The raise has to cross one Rust frame to reach
the barrier, and `panic = "abort"` puts an abort-on-unwind shim on exactly that
boundary. `objc2::exception::catch` — which this crate has always used, on the
same geometry — documents the identical limitation, and `catch_unwind` is inert
there too. Under `panic = "abort"` you get what you had before this barrier
existed: nothing is newly broken, and nothing is quietly weakened.

## System floor

Every entry point is built for the same systems: macOS 15, iOS 18, tvOS 18 and
visionOS 2 (`SYSTEM_FLOOR`). The floor is where the newest Vision class any
entry point builds arrives: `VisionAnalyzer` always builds
`VNCalculateImageAestheticsScoresRequest`, which is
`API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0), visionos(2.0))`. Every other
class the nine constructors build is older.

Below the floor, every constructor refuses with `AnalyzeErrorKind::BelowFloor`
as its first act, before it sends a message or resolves a class, and the message
names the entry point and the floor. That refusal replaces a panic: resolving a
Vision class below its own floor panics. `AnalyzeErrorKind::Unsupported` keeps
its other meaning, a platform with no Vision at all, so a caller tells an old
system from a wrong one by the kind.

A refusal needs a process to refuse in, and the loader refuses to start a
binary whose strong imports its system lacks, before `main`. So the crate
imports no Vision symbol: every class, selector and constant it reads is
resolved by name, after the floor check (the census is in `src/floor.rs`).
What it still links strongly is Vision itself and CoreML, through
`objc2-vision`'s dependencies, which arrive at macOS 10.13, iOS 11 and tvOS 11.
Every other framework and symbol it imports is older than the oldest systems
rustc supports. A binary deployed below macOS 10.13, iOS 11 or tvOS 11, as
rustc's defaults for x86_64 macOS (10.12), iOS and tvOS (10) are, starts on
the systems those two frameworks predate only if it links them weakly:

```sh
RUSTFLAGS="-C link-arg=-Wl,-weak_framework,Vision -C link-arg=-Wl,-weak_framework,CoreML"
```

A consumer that enables `objc2`'s `unstable-static-class` feature makes every
Vision class a strong link-time import (`OBJC_CLASS_$_…`), as `objc2` documents:
dyld then refuses such a binary at launch on a system older than a class it
references, before `BelowFloor` can answer. That is the trade-off of opting into
an unstable feature that changes linking. This crate does not enable it.

The system is asked once, through `objc2`'s availability check, which reads the
version the way Apple's own `@available` does (Mac Catalyst and the simulators
included), and the answer is kept for the process.

## Requirements

- macOS 15, iOS 18, tvOS 18 or visionOS 2 (Vision.framework is Apple-only); see
  [System floor](#system-floor).
- A working `objc2` toolchain (Xcode command-line tools).
- Rust **1.100** or newer (edition 2024).

On every other target the `cfg(target_vendor = "apple")` gates drop the platform
deps entirely and `analyze_keyframe` reports `AnalyzeErrorKind::Unsupported`, so
downstream workspaces can keep `avanalyze` in their dependency tree
unconditionally.

## Layout

One module per entry point, each holding its own requests, its own extractors,
and the traits it builds:

- `src/analyzer.rs` — `VisionAnalyzer`, the eight batched detections.
- `src/analysis.rs` — `Analysis<D>`, the eight-slot output carton.
- `src/contract.rs` — the core `Detections` bundle and the seven traits it names.
- `src/text.rs`, `src/barcode.rs` — the two readers and their traits.
- `src/face.rs` — `FaceDetector`, `FaceDetection`, `FaceKeypoints`.
- `src/face_landmarks.rs` — `FaceLandmarker` and the region traits.
- `src/body_pose.rs`, `src/hand_pose.rs`, `src/animal_pose.rs` — the pose entry
  points, their traits, `Chirality`, `HeightEstimation`.
- `src/person_mask.rs` — `PersonMasker`, both mask traits, the pixel-buffer copy.
- `src/plane.rs` — `PixelPlane`, `PixelFormat`, and the decoded-size ceiling
  both doors enforce. No platform code: a plane's rules are arithmetic.
- `src/ffi.rs` — the shared Vision boundary: coordinate conversion, resource
  ceilings, both exception barriers, and the two doors' one divergence —
  encoded bytes to `NSData`, a plane to a `CGImage`.
- `src/objc_simd_shim.m` — the one message send Rust cannot make itself, because
  rustc cannot receive a `simd_float4x4`.
- `src/objc_cxx_barrier.mm` — the barrier no Apple framework exception crosses:
  one `try`, four outcomes, and a rethrow for the Rust panics that are not its
  to catch.
- `src/conformance.rs` — runnable assertions, per entry point.
- `src/options.rs` — per-entry configuration knobs
  (`AppleVisionTextOptions`, `AppleVisionFaceOptions`, …) and `AnalyzeOptions`.
- `src/error.rs` — `AnalyzeError` and its five kinds.
- `src/floor.rs` — `SYSTEM_FLOOR`, written once, and the one check every
  constructor makes first.

## License

`avanalyze` is licensed under either of

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT license](LICENSE-MIT)

at your option.

[Github-url]: https://github.com/findit-studio/avanalyze
[doc-url]: https://docs.rs/avanalyze
