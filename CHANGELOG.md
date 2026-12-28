# Changelog

## 0.8.2 — 2026-12-28

### Internal

- **`packvec` `0.2` → `0.3`** (#48). Updates internal Apple-target `Utf8Bytes`
  storage to `packvec` `0.3`. No public API, MSRV (`1.100`), or native shim
  ABI changes.

## 0.8.1 — 2026-12-25

### Internal

- **Internal string storage moves from `smol_str` to `packvec::Utf8Bytes`** (#45).
  On Apple targets (`cfg(target_vendor = "apple")`), internal Objective-C /
  Vision string buffers and test helpers use `packvec` 0.2 in place of
  `smol_str`. MSRV moves from Rust `1.95` to `1.100` to match `packvec` 0.2
  (`core::alloc::Allocator`). No public API, error variant, serde
  representation, or native shim ABI (`avanalyze_0_8_objc_simd_shim`) changes.

## 0.8.0 — 2026-10-23

Two arrivals.

Text recognition reads the language the text is written in. `TextRecognizer`
built its request at revision 3 and set nothing else, so Vision's defaults
applied — an English-only roster, language detection off — and a Chinese banner
came back as Latin letters, or not at all (avanalyze#40). The request's own
properties are now options, set on the request when the recognizer is built,
and the default turns language detection on.

And the crate has one system floor, macOS 15, iOS 18, tvOS 18 and visionOS 2,
which every entry point checks first. Until now no floor was declared, so each
constructor resolved its Vision classes unguarded, and below a class's own floor
that panics:
- `VisionAnalyzer` below macOS 15, where its aesthetics request arrives;
- the 3-D body pose, person instance mask and animal pose below macOS 14;
- text below macOS 10.15.

The barcode detector pinned revision 4, which arrives at macOS 14. Below the
floor every constructor now refuses with `AnalyzeErrorKind::BelowFloor` instead.

For that refusal to be reachable a process must start below the floor, so the
crate imports no Vision symbol at all. The four `…JointsGroupNameAll` keys the
pose extractors read — macOS 11 and 14, iOS and tvOS 14 and 17 — were Rust
`extern` statics, which are strong imports, and the loader refused to start a
binary holding them on a system without them, before `main`. They are now
resolved by name, after the floor check. Every class and selector is resolved
by name at run time, after it too, and each is at or below the floor; the
`floor` module's census lists them all with their releases. What a binary
still links strongly is Vision itself and CoreML, through `objc2-vision`'s
dependencies, which arrive at macOS 10.13, iOS 11 and tvOS 11. A binary
deployed below those, as rustc's defaults for x86_64 macOS, iOS and tvOS are,
starts on the systems they predate only if it links both weakly
(`-C link-arg=-Wl,-weak_framework,Vision`, and the same for `CoreML`). A
consumer that enables `objc2/unstable-static-class` makes every Vision class a
strong link-time import, so such a binary does not launch below each class's
release, and `BelowFloor` cannot answer there: that feature is the consumer's
trade-off, and the crate does not enable it.

### Added

- **`SYSTEM_FLOOR` and `AnalyzeErrorKind::BelowFloor`.** `SYSTEM_FLOOR` names
  the oldest systems the crate is built on, macOS 15, iOS 18, tvOS 18 and
  visionOS 2. Below them every entry point's constructor refuses with
  `BelowFloor` as its first act, before it sends a message or resolves a class,
  and the message names the entry point and the floor. The floor is where the
  newest class any entry point builds arrives:
  `VNCalculateImageAestheticsScoresRequest`, which `VisionAnalyzer` always
  builds, is `API_AVAILABLE(macos(15.0), ios(18.0), tvos(18.0), visionos(2.0))`.

- **`AppleVisionTextOptions` carries the text request's own properties.** Eight
  fields join `min_text_len` and `max_candidates_per_observation`, each with a
  `with_…` / `set_…` / getter triad, a serde default, and — the two lists
  aside, which default to empty — a public `DEFAULT_…` constant:

  | option | default | what it does |
  |---|---|---|
  | `languages: Vec<String>` | empty: Vision's own roster, English | `recognitionLanguages`, best first |
  | `detect_language: bool` | `true` | `automaticallyDetectsLanguage`, revision 3 and later |
  | `recognition_level: TextRecognitionLevel` | `Accurate` | `recognitionLevel` |
  | `language_correction: bool` | `true` | `usesLanguageCorrection` |
  | `custom_words: Vec<String>` | empty | `customWords` |
  | `min_text_height: f32` | `0.0` | `minimumTextHeight`, a fraction of the image height |
  | `revision: usize` | `3` | the request revision |
  | `min_confidence: f32` | `0.0` | drops a reading Vision scored below it |

  `TextRecognizer::new` sets the first seven on the request, once: they follow
  the recognizer, not the call, as `HandPoser`'s `maximum_hand_count` already
  did. `min_confidence` is a gate on what comes back and is read per call,
  like the two gates before it. The names are the words mediagraph's text node
  already uses for its engine tier — recognition level, language roster,
  language correction, custom words, minimum text height, minimum confidence,
  request revision — so that node can forward them as they are.

  Every default on the request is Apple's own but one: `detect_language` is
  `true` where Vision's is `false`. An empty roster or custom-word list is
  never sent, so the request keeps what Vision built it with.

- **`TextRecognitionLevel`** — `Accurate`, the default, or `Fast`, spelled
  `"accurate"` and `"fast"` in a config. The fast level reads Latin-script
  languages only. `#[non_exhaustive]`.

- **`AnalyzeErrorKind::InvalidOptions`, and refusals by name.** Vision refuses
  none of these itself, or not where anyone looks: handed a language it does
  not list, or detection it cannot honour, it reads on its default roster and
  reports success, and handed a revision it does not implement it fails every
  frame, one at a time. `TextRecognizer::new` now refuses, naming the value:
  - a `revision` the text request class does not list in its
    `supportedRevisions` on this host — and names the ones it does;
  - `detect_language = true` at revision 1 or 2, where Apple documents
    detection as a no-op — and names what would be taken,
    `detect_language = false`, or revision 3 where the host implements it;
  - a tag in `languages` the request does not list in
    `supportedRecognitionLanguages` for that revision and recognition level —
    and names the ones it does. The match is exact. Vision lists `ja-JP`, so a
    bare `ja` is refused: Vision does read some spellings it does not list,
    but that is not something it promises, and a tag it silently ignores is
    the very failure avanalyze#40 reported;
  - a `min_confidence` or `min_text_height` outside `0..=1`, or not a number.

  `recognize` and `recognize_pixels` refuse a per-call `min_confidence` outside
  `0..=1` the same way, before the input is looked at. A Vision error in place
  of the language list is `AnalyzeErrorKind::RequestFailed`.

### Changed

- **Language detection is on by default.** A recognizer built from
  `AppleVisionTextOptions::new()` reads Chinese and Japanese where 0.7 read
  Latin letters or nothing, and still reads English. A caller that wants 0.7's
  request exactly sets `with_detect_language(false)`: every other default
  leaves the request as Vision builds it.
- **Breaking: `AppleVisionTextOptions` is no longer `Copy`.** The roster and the
  custom words are lists. It is still `Clone`, and every entry point already
  takes it by reference.
- **Breaking: `AnalyzeErrorKind` has two more kinds, `InvalidOptions` and
  `BelowFloor`, and is `#[non_exhaustive]`.** A `match` on it needs a wildcard
  arm, so a later kind is not another breaking release. `Unsupported` keeps
  its first meaning, a platform with no Vision at all; an Apple system older
  than the floor is `BelowFloor`.
- **Breaking: every entry point has one system floor, macOS 15, iOS 18, tvOS 18
  and visionOS 2 (`SYSTEM_FLOOR`), checked once and first.** `VisionAnalyzer`,
  `TextRecognizer`, `BarcodeDetector`, `FaceDetector`, `FaceLandmarker`,
  `BodyPoser`, `HandPoser`, `AnimalPoser` and `PersonMasker` refuse below it
  with `BelowFloor`, where 0.7 panicked resolving a class the system did not
  have. Entry points whose classes are older — face detection and landmarks,
  hand pose, 2-D body pose, text — ran on macOS 11 to 14 under 0.7 and now
  refuse there: one floor for the crate means one question for a consumer and
  one answer to keep true. On the text recognizer, revision 2 or 1 is still a
  choice above the floor, with `detect_language = false`.

### Internal

- **The floor is written once.** A `floor!` macro in `src/floor.rs` holds the
  four versions. `SYSTEM_FLOOR`, the `objc2::available!` literals and the
  version the test seam compares against all expand from it, so the three
  cannot disagree. The system is asked once, through `objc2`, which reads the
  version as Apple's own availability check does (Mac Catalyst and the
  simulators included), and the answer is kept for the process.
- **A test seam simulates the system version.** A `cfg(test)` thread-local,
  set through a scoped guard, puts a simulated version in place of the system's
  answer. `src/tests/floor.rs` drives every entry point through it: refused at
  14.9, admitted at 15.0. The check itself still runs as written.
- **The native shim's version-scoped names move to `0_8`.** `SHIM_ABI_TAG` in
  `build.rs`, the `links` key in `Cargo.toml`, and every hand-written copy
  `assert_versioned_names_are_consistent` cross-checks move from `0_7` to `0_8`
  together. `build.rs` still fails the build on every host if any copy drifts.
- **Core Text renders the text laws' page.** `src/tests/text.rs` sets a
  Chinese, a Japanese and an English line into a Core Graphics bitmap with
  Core Text and reads it through the pixel door, so no CJK fixture is vendored.
  `objc2-core-text` joins the Apple-only dev-dependencies for it, with the
  `objc2-core-foundation` features its attributed string needs.
- **The class's revisions are asked of the class.** `supportedRevisions` is a
  class property the objc2-vision binding declares once, on `VNRequest`; called
  through it, the question reaches the base class, whose answer is not the text
  request's. The constructor sends the message to `VNRecognizeTextRequest`
  itself.

## 0.7.0 — 2026-09-21

Every Vision request this crate builds pins a revision with `setRevision`, and
until now that number went nowhere a caller could read: the only door was
`log_request_revisions`, a `tracing`-gated diagnostic that wrote it to a log
line rather than returning it. A consumer that stamps a detection with the
engine that produced it — mediagraph's provenance column, most immediately —
had a capability and a kit but no way to name which revision of it ran.

### Added

- **`Revisions<P, const N: usize>`, and a reader on every multi-request entry
  point.** `VisionAnalyzer::revisions() -> Revisions<VisionAnalyzerRevisions, 8>`,
  `FaceDetector::revisions() -> Revisions<FaceDetectorRevisions, 3>`,
  `BodyPoser::revisions() -> Revisions<BodyPoserRevisions, 2>` and
  `PersonMasker::revisions() -> Revisions<PersonMaskerRevisions, 2>` each
  return the revisions they pinned at construction, one entry per request, in
  construction order. `Revisions` is one type shared by all four rather than a
  bespoke struct per entry point: it renders through `Display` as
  `<request>@<revision>,<request>@<revision>,…`, walks the same list through
  `IntoIterator<Item = (&'static str, usize)>`, and each entry point also gets
  its requests back by name as an inherent method (`revisions.classify()`,
  `revisions.face_landmarks()`, `revisions.body_pose_3d()`, and so on).

  **The producer is a type parameter, not a request count.** `P` is a
  zero-size marker — `VisionAnalyzerRevisions`, `FaceDetectorRevisions`,
  `BodyPoserRevisions`, `PersonMaskerRevisions` — so the named getters belong
  to the entry point that pinned the roster. `BodyPoser` and `PersonMasker`
  both own exactly two requests; keyed by count alone they would have shared
  one set of getters, and a mask roster would have answered `body_pose()` with
  a person-segmentation revision.

  `BarcodeDetector` and `TextRecognizer` each own exactly one request, so
  they get no wrapper: `BarcodeDetector::revision() -> usize` and
  `TextRecognizer::revision() -> usize` are the whole answer.

  Every value is read back from the request object's own `revision()` after
  `setRevision` pinned it — never from a second constant kept beside that
  call — so a reader can never drift from what the request itself would
  answer. The read happens **once, inside the constructor's own exception
  barrier**, and every reader returns that cached answer, so none of them
  sends an Objective-C message of its own or can let a Vision raise cross into
  Rust. `log_request_revisions` on all six entry points now renders the same
  cached roster instead of spelling the fields out a second time.

  The readers are `cfg(target_vendor = "apple")`, like the requests they
  report on: this crate targets Apple and merely keeps compiling elsewhere.

### Behaviour

- **No detection changes.** This is a read door on state every affected entry
  point already held; no request, revision, option or output type moved.

### Internal

- **The native shim's version-scoped names move to `0_7`.** `SHIM_ABI_TAG` in
  `build.rs`, the `links` key in `Cargo.toml`, and every hand-written copy
  `assert_versioned_names_are_consistent` cross-checks — the exported
  functions and `@interface`/`@implementation` pairs in `objc_simd_shim.m`,
  `objc_simd_shim_test.m`, `objc_cxx_barrier.mm` and `objc_cxx_barrier_test.mm`,
  the Rust `extern`s in `ffi.rs`, and both test archives' `#[link]` attributes
  in `tests/ffi.rs` and `tests/native_barrier.rs` — move from `0_6` to `0_7`
  together, the same discipline every version bump has followed since the tag
  existed. `build.rs` still fails the build on every host if any copy drifts.

## 0.6.0 — 2026-09-04

Three arrivals. The engine grows a second door — pixels a caller has already
decoded, in place of encoded JPEG bytes — and nothing about the first door
changes. `detect_3d`, which produced nothing in every released version,
produces poses. And nothing Apple raises kills the process any more: an
exception out of Vision, CoreML or the Neural Engine layers beneath them
refuses the call it came from instead of aborting the worker, which is why
every entry point's constructor is now a `Result`.

### Added

- **A raw-pixel door on all eleven analysis methods.** Every entry point gains
  a twin that takes a `PixelPlane` instead of `&[u8]`:
  `VisionAnalyzer::analyze_keyframe_pixels`, `TextRecognizer::recognize_pixels`,
  `BarcodeDetector::detect_pixels`, `FaceDetector::detect_pixels`,
  `FaceLandmarker::detect_pixels`, `BodyPoser::detect_2d_pixels` /
  `detect_3d_pixels`, `HandPoser::detect_pixels`, `AnimalPoser::detect_pixels`,
  `PersonMasker::instance_masks_pixels` / `segmentation_masks_pixels`. Purely
  additive: no existing signature moved, and the JPEG doors stay first-class,
  undeprecated, and unchanged in behaviour.

  The door exists because a pipeline that holds decoded frames was paying to
  encode a picture it already had so that Vision could decode it again — and
  paying it once per detector. A caller running four of these entry points over
  one frame paid for four encodes and four decodes of the same pixels.

  Both doors are one body per capability: the public methods differ only in
  what they hand to the shared preamble, so the requests performed, the options
  read, the resource ceilings, the per-detector Objective-C exception barrier
  and the output vocabulary are the same object either way, not two
  implementations kept in step.

- **`PixelPlane` and `PixelFormat`.** A plane is a borrowed byte slice plus
  `width`, `height`, `stride` and format; `PixelPlane::new` takes the stride
  and `PixelPlane::packed` computes it for the unpadded case. Construction is
  the contract — a zero dimension, a stride narrower than one row, a byte
  extent past `MAX_DECODED_IMAGE_BYTES` (the same 512 MiB ceiling the JPEG
  door's SOF preflight enforces) and a buffer shorter than the geometry claims
  are all refused there, as `AnalyzeErrorKind::RequestFailed`, the same kind
  the JPEG door already returns for an input it will not put in front of
  Vision. The extent is `stride * (height - 1) + row_bytes`, so a buffer that
  ends with the last pixel rather than with a final row of padding is a whole
  image. Every product is checked rather than wrapped.

  `PixelFormat` is `Rgb8`, `Rgba8`, `Bgra8`, `Gray8` — the interleaved 8-bit
  layouts a decoder hands back — and is `#[non_exhaustive]`, so more can be
  admitted without a break. The alpha byte of the two 32-bit formats names
  where the colour bytes sit and is never read: a plane is presented to Vision
  as opaque whatever it holds, so straight and premultiplied alpha give the
  same detections and a caller whose fourth byte is padding need not zero it.

### Behaviour

- **The pixel door copies the plane once, on purpose — and exactly once.** The
  `CGImage` is backed by Core Foundation, which copies what it is given and
  then owns it, not by a borrow of the caller's slice. Apple does not promise
  Vision releases the image before `performRequests` returns, and a framework
  outliving the borrow would be reading freed memory, undefined behaviour
  rather than a wrong answer, so the borrow is not staked on it. The caller's
  slice is untouched and free the moment the call returns, whoever is still
  holding the image.

  One copy is also the whole cost: a tight plane — every `PixelPlane::packed`
  caller — is already the tight buffer, so `CFDataCreate` copies straight out
  of it, and a padded plane is appended row by row into a `CFMutableData` sized
  up front, so the padding is dropped *during* that copy rather than by a
  compacting pass alongside it. Peak memory is therefore the caller's plane
  plus one copy of it, the same doubling `MAX_INPUT_IMAGE_BYTES` is written
  against for the JPEG door, and the floor for a door that must own its bytes.

  Every allocation on the path is fallible: `CFDataCreate` and
  `CFDataCreateMutable` report failure as null, which becomes an
  `AnalyzeErrorKind::RequestFailed` like any other refusal, and the appended
  length is verified against the length asked for. No Rust-side infallible
  allocation is on the pixel path at all, so a plane the machine cannot hold
  costs the frame, never the worker.

- **Detections agree across the doors to within the decode paths' own
  difference, not bit for bit.** Vision sees a compressed stream through one
  door and pixels through the other, so its preprocessing differs slightly.
  Measured on an Apple host over the crew fixture: three faces through each
  door, agreeing to under 0.002 in every normalized coordinate and 0.005 in
  confidence, and the two doors do not return one frame's faces in the same
  order. Where a claim can be exact it is asserted exactly: each format's
  Core Graphics mapping is checked by rendering the built image back out and
  comparing channels, so a swapped red and blue is a byte mismatch rather than
  a plausible detection.

- **A third fixture, `tests/fixtures/qr_code.jpg`.** Generated for this
  repository — no licence, no provenance chain — carrying the payload
  `AVANALYZE-PIXEL-DOOR`. The barcode capability has no positive material in
  the other two fixtures, so without it a barcode door that silently returned
  nothing would pass every test in the suite: `run_requests` reports a caught
  Objective-C exception as `Ok` with an empty fallback, and "returned `Ok`" is
  not a claim about detections. Both doors must now decode the payload itself.

- **No new crate enters the dependency graph.** `objc2-core-graphics` was
  already there through `objc2-vision` and `objc2-core-video`; the door makes
  the edge direct and names three features (`CGImage`, `CGDataProvider`,
  `CGColorSpace`). `Cargo.lock` does not move.

### Breaking

- **The nine entry-point constructors return `Result<Self, AnalyzeError>`.**
  `VisionAnalyzer::new`, `TextRecognizer::new`, `BarcodeDetector::new`,
  `FaceDetector::new`, `FaceLandmarker::new`, `BodyPoser::new`,
  `HandPoser::new`, `AnimalPoser::new` and `PersonMasker::new` each returned
  `Self`; every one now returns a `Result`, so every construction site gains a
  `?`.

  Constructing an entry point builds its Vision requests, and building a Vision
  request loads a model — which is exactly where Apple's stack raises instead
  of returning. An infallible constructor had nowhere to put that, and this is
  not hypothetical; see *Fixed*.

- **`AnalyzeErrorKind` gains `Environment`, and the enum is not
  `#[non_exhaustive]`.** A downstream `match` naming `RequestFailed` and
  `Unsupported` and nothing else stops compiling until it names the third, and
  a `serde` round-trip gains a third string. The enum stays exhaustive on
  purpose — its own documentation calls the failure surface "deliberately
  tiny" — so a new kind is a break the consumer sees rather than a case a
  wildcard swallows.

  The variant is what the barrier returns: Apple's native stack raised, this
  crate caught it, and the message carries the exception's own name and reason.
  It is per-call rather than `Unsupported` because it is a host refusing one
  model, not a platform lacking Vision — a sibling entry point whose model does
  load is unaffected.

- **`BodyPose3DJoint::try_new` takes `Option<f32>` for `confidence`, and the
  engine always passes `None`.** Apple's 3-D point hierarchy declares no
  confidence at any level: `VNPoint3D` has `position`, `VNRecognizedPoint3D`
  adds `identifier`, `VNHumanBodyRecognizedPoint3D` adds `localPosition` and
  `parentJoint`, and that is the whole roster. Confidence lives on the *2-D*
  road, at `VNDetectedPoint`, in a hierarchy the 3-D points do not descend
  from; the runtime agrees, answering `respondsToSelector:@selector(confidence)`
  with `NO` for every 3-D point.

  This is the same ruling `capture_quality`, `roll`, `yaw` and `pitch` already
  got: what Vision does not report is `None`, never a substituted `0.0`. A
  vocabulary that needs a number makes that collapse itself, in its own
  adapter, where it is one visible line.

- **`AppleVisionBodyPose3DOptions::min_joint_confidence` is gone**, with its
  `DEFAULT_MIN_JOINT_CONFIDENCE`, `with_`/`set_` builders and getter. It was a
  floor on a reading that does not exist, and it never once ran: the send that
  fetched the value it compared against raised, so every 3-D joint was dropped
  in every released version. No observable behaviour is removed with it. The
  section itself stays, empty, for a future 3-D knob; like every options type
  in this crate it tolerates unknown fields, so a config still naming the key
  parses and drops it.

### Fixed

- **An exception out of Apple's stack killed the process instead of failing the
  call.** Rust's `catch_unwind` aborts the moment a FOREIGN exception reaches
  it — `fatal runtime error: Rust cannot catch foreign exceptions` — and
  Apple's frameworks raise foreign exceptions. Every such raise therefore took
  the whole worker down at whichever `catch_unwind` it met first, the test
  harness's included. A daemon that indexes media has to refuse one frame, not
  die.

  Measured, not supposed: on a host whose Neural Engine is denied — a sandbox
  that refuses the ANE device, a policy that withholds it —
  `VNDetectHumanBodyPose3DRequest`'s own initialiser raises
  `EspressoPlanFailure` out of the model load, before any image exists to
  blame. That is the shape `src/tests/ane_denied.rs` keeps.

  Every path that can enter CoreML now runs inside a barrier: the nine
  constructors, the image preparation, each `performRequests`, each extraction.
  What the barrier catches becomes `AnalyzeErrorKind::Environment`; what it
  cannot name keeps unwinding. `objc2::exception::catch` alone was not enough —
  it is `@catch (id)`, which matches Objective-C objects and deliberately lets
  a C++ exception through, and Vision sits on CoreML, CoreML on Espresso and
  ANECF, which are C++ libraries.

  A Rust panic raised inside a guarded call is *not* caught, and is not meant
  to be: none of the barrier's clauses names it, so it passes through the frame
  and is caught by the runtime that raised it. A consumer whose vocabulary
  constructor panics still gets their panic.

  One precondition, stated because no barrier of this shape could avoid it: it
  needs `panic = "unwind"`, the default. The raise has to cross one Rust frame —
  the callback — to reach the `try`, and `panic = "abort"` puts an
  abort-on-unwind shim on exactly that boundary. `objc2::exception::catch`,
  used in this crate since long before the barrier existed and built on the
  same geometry, documents the identical limitation. Under `panic = "abort"` a
  consumer gets what they had before: nothing is newly broken.

- **`BodyPoser::detect_3d` produced nothing, through either door, in every
  released version — and the road under it was broken twice.**

  *The selector.* `body_pose.rs` sent `confidence` to a
  `VNHumanBodyRecognizedPoint3D`, which declares no such method. A debug build
  panicked into the crate's `catch_unwind`; a release build raised
  `doesNotRecognizeSelector:` into the Objective-C barrier. Either way every
  joint was dropped, so every pose was empty, so no pose was ever emitted.

  *The ABI, underneath it.* `-[VNPoint3D position]` returns a
  `simd_float4x4` — a homogeneous vector aggregate Apple returns in v0-v3.
  rustc's AArch64 `extern "C"` returns a vector aggregate in registers only
  when the whole aggregate is 64 or 128 bits; at 512 it uses the x8 hidden
  pointer instead. Measured, not assumed: for a `#[repr(C)]` struct of four
  `float32x4_t`, rustc emits `mov x8, sp` before the call, while Clang emits
  `stp q0, q1` / `stp q2, q3` from the returned registers. The callee wrote
  registers; Rust read a stack buffer nobody had written. Every joint carried
  stale stack bytes reinterpreted as metres — around `1e26`, and *finite*, so
  every finiteness check in the crate passed them. No Rust type fixes this:
  `#[repr(simd)]` is unstable and would not help, since the rule rejects the
  aggregate's size rather than its element, and a float HFA reaches only the
  low half of each register — enough for a translation's `x` and `y`, never its
  `z`. The send is therefore made in Objective-C, in
  `src/objc_simd_shim.m`, compiled by `build.rs` on Apple targets only.

  Objective-C rather than C, because the convention is not one thing. x86_64
  returns this matrix as MEMORY class, which the runtime reaches by
  `objc_msgSend_stret` — a dispatcher that does not exist on arm64, where the
  matrix is a vector aggregate and the ordinary `objc_msgSend` is correct. The
  shim types the send rather than choosing a dispatcher, so Clang selects it per
  target and this crate holds no architecture table whose wrong cells would be
  memory corruption. Measured on both: the arm64 object's only dispatcher symbol
  is `_objc_msgSend$position`, the x86_64 object's is `_objc_msgSend_stret`.
  Typing the send also fixes the selector, which removes the seam's sharpest
  edge — a caller can no longer name a method whose return type disagrees with
  the convention being used to read it.

  The read now also checks the matrix's bottom row is `(0, 0, 0, 1)` before
  believing its last column. That is the invariant of any 4x4 affine transform,
  and it is what a broken read fails: the defect above produced coordinates
  that were finite and plausible-looking, which no other guard in the crate
  objected to.

  `apollo11_crew.jpg` carries a 3-D pose, so the capability joins the roster's
  positive set through both doors instead of being named as a hole. The
  coverage splits by what each half can actually prove. `src/tests/ffi.rs`
  reads a matrix of sixteen literals off an Objective-C object built for the
  purpose (`src/objc_simd_shim_test.m`) and asserts every float exactly — that
  is the ABI, and nothing about it can drift. `src/tests/body_pose.rs` then runs
  the photograph and asserts the invariants of a human skeleton in model space:
  rooted at the hip, hips symmetric about the root, head above them, ankle
  below, and nothing further from the root than a person is tall — which the
  `1e26`-metre garbage fails on magnitude and a transposed read fails on the
  hips. Vision's coordinates are neural-network output, pinned to a host, an OS
  release and an execution backend, so they are recorded as provenance rather
  than asserted; CI runs a floating `macos-latest` runner, and a correct
  implementation should not go red on a runner change. The affine gate is pure
  Rust and is tested directly on synthetic matrices, including the `3e-45`
  corner the real defect produced — Vision never returns a matrix that fails it,
  so that branch has no other way to be covered.

### Internal

- **A second native half: `src/objc_cxx_barrier.mm`, Objective-C++, with its
  synthetic-throw twin beside it.** Catching both worlds takes one `try` that
  can name both — `catch (NSException *)` needs the Objective-C half of the
  compiler and `catch (const std::exception &)` the C++ half, and the two are
  one mechanism only inside a translation unit that speaks both. It exports one
  function: run a callback, report what came out as a status code plus a
  message. Rust calls it through `extern "C-unwind"`.

  Every clause is a NAMED type and there is deliberately no `catch (...)`. A
  Rust panic is foreign to C++ exactly as an `NSException` is foreign to Rust,
  so `catch (...)` would match one, and no inspection inside the handler makes
  that safe: `__cxa_begin_catch` runs before any check the handler could make,
  and the Rust Reference gives no guarantees about a foreign runtime disposing
  of a panic payload. `src/tests/native_barrier.rs` pins that residual with a
  child process, so re-adding a `catch (...)` fails a test rather than passing
  one.

  The autorelease pool is an RAII guard rather than an `@autoreleasepool`
  block, because a C++ destructor is emitted as a normal AND an EH cleanup
  while the language construct's pop is not run on the pass-through path.
  Measured on arm64 and x86_64: a sentinel autoreleased under the guard is
  deallocated on all three paths — normal return, matched catch, pass-through —
  and under the block on only the first two. Without it, a refusal a caller
  retries would strand a pool boundary and everything autoreleased after it,
  once per attempt. The pop is a cleanup and never a catch, which is what keeps
  a Rust panic's crossing supported rather than merely observed.

- **The translation unit that needs `Foundation` names it.**
  `catch (NSException *)` binds `_OBJC_EHTYPE_$_NSException`, which lives in
  Foundation. It arrives through a dependency's own link directive today, but a
  barrier that silently stops catching Objective-C exceptions if that directive
  ever moves is not a barrier. A duplicate `-framework` on the link line is
  free.

- **`cc` joins the build dependencies, for Apple targets only.** It compiles
  the one Objective-C function above, without ARC — nothing there is retained,
  released or stored. Every other target builds the crate's stubs and needs no
  C toolchain, and docs.rs — which documents this crate for an Apple target but
  has no Clang for one — skips the compile, as `objc2-exception-helper` already
  does in this crate's graph.

  Both halves of that boundary admit unwinding, because a Vision raise has to
  cross it to reach the barrier that catches it: the shim is compiled with
  exception support so its frame is not `nounwind`, and the Rust declaration is
  `extern "C-unwind"`. `src/tests/ffi.rs` raises
  `doesNotRecognizeSelector:` straight through the shim and asserts the
  fallback comes back, so a regression aborts the test binary rather than
  passing quietly.

- **The native names carry the crate's major.minor, and the package declares
  `links`.** C has no namespaces, and Cargo permits two semver-incompatible
  versions of one crate in a single graph. An unversioned shim would publish
  two definitions of one symbol into one process, and the linker would bind
  both Rust wrappers to whichever archive member it reached first — a
  calling-convention mismatch rather than a link error on the day the two shims
  differ. So the exported function is `avanalyze_0_6_vn_point3d_position`, the
  static archive is `avanalyze_0_6_objc_simd_shim`, and `links` names the same
  string, which is how `objc2-exception-helper` — already in this crate's graph
  — scopes `objc2_exception_helper_0_1`. Neither C nor Rust can build a linkage
  name out of a value at compile time, so the remaining sites spell the tag out;
  `build.rs` holds it in one constant, checks it against the package version,
  and reads every hand-written copy back out of the files, so a bump that
  updated some of them and not the rest is a build error rather than a silent
  re-collision.

  The barrier joined that discipline when it arrived — `avanalyze_0_6_guard`
  and `Avanalyze_0_6_GuardBody` beside the shim's names, four archives in all —
  and the guard's roster is now twenty-two sites. It names BOTH sides of every
  pair: the C definition and the Rust `extern`, the `@interface` and the
  `@implementation`. One side moving alone is already loud, a link error or a
  compile error; it is a bump that misses both halves of a name that builds,
  links, passes the ABI test, and ships the previous version's symbol under the
  new one.

- **The deterministic test object is compiled into an archive of its own, which
  nothing links.** It would have been natural to put it beside the shim as a
  second translation unit and rely on the linker to leave it alone, and that
  would have been wrong: `-ObjC`, `-all_load` and `-force_load` load every
  archive member defining an Objective-C class whether or not anything
  references it, and `-ObjC` is routine in Apple application builds. So the test
  object gets its own archive, compiled with cargo metadata suppressed, and the
  only thing naming it is a `#[link]` attribute that exists solely in a
  `cfg(test)` build. A consumer's link line never contains it.

## 0.5.0 — 2026-09-02

The one 18-seat bundle becomes nine entry points, each owning exactly its own
Vision requests.

### Breaking

- **`VisionAnalyzer` keeps eight detections and loses ten.** It now owns eight
  Vision requests — classification, human rectangles, animal recognition, both
  saliency passes, horizon, document segmentation, aesthetics — and
  `analyze_keyframe` performs only those. Text, barcodes, faces, landmarks,
  poses and masks each moved to their own entry point. The old shape charged
  every consumer for every capability: asking for one text run constructed
  nineteen requests and ran nineteen models. A consumer of one capability now
  constructs one entry point, loads one model, and names one output type.
- **`Analysis` shrinks from eighteen slots to eight** —
  `classifications`, `human_subjects`, `animal_subjects`,
  `attention_saliency`, `objectness_saliency`, `document_segments`, `horizon`,
  `aesthetics`. The `faces`, `face_landmarks`, `body_poses`, `hand_poses`,
  `body_poses_3d`, `person_instance_masks`, `person_segmentation_masks`,
  `animal_body_poses`, `text_detections` and `barcodes` slots are gone; their
  entry points return a plain `Vec` instead.
- **The `Detections` bundle names seven associated types, not twenty-one** —
  `BoundingBox`, `Detection`, `SubjectDetection`, `SaliencyRegion`,
  `HorizonInfo`, `DocumentSegment`, `Aesthetics`. Every other trait is now
  reached directly, as a single generic parameter on the entry point that
  builds it, and lives in that entry point's module.
- **New entry points**, each with `new(&Options)` plus its own detection
  method, each returning `Result<Vec<_>, AnalyzeError>`:
  `TextRecognizer::recognize`, `BarcodeDetector::detect`,
  `FaceDetector::detect`, `FaceLandmarker::detect`, `BodyPoser::detect_2d` /
  `detect_3d`, `HandPoser::detect`, `AnimalPoser::detect`,
  `PersonMasker::instance_masks` / `segmentation_masks`.
- **`TextDetection::try_new` gains `observation: usize, rank: usize`.** One
  Vision observation is one text region and can yield several candidate
  readings of it, every one re-using the observation's box — so the box alone
  could not tell two readings of one region from two overlapping regions. Both
  indices were already in the engine's candidate loop and were being discarded
  at the seam; they are now threaded out. `observation` indexes the observation
  within the call's results, `rank` the candidate within that observation
  (`0` = Vision's best). A consumer that keeps only `rank == 0` gets one row per
  region; one that keeps them all can rank, diff or vote across readings without
  inventing an identity of its own. Both are per call and mean nothing across
  calls.
- **`FaceDetector` fuses three passes into one record per face**, and
  `FaceDetection::try_new` gains `keypoints: Option<FaceKeypoints>`. The
  face-rectangles pass is the detection spine; its observations are handed to
  the capture-quality and landmarks requests, which return them enriched with a
  quality reading and with the 76→5-point reduction. `keypoints` is `None` where
  Vision returned no landmark set for that face or the engine could not complete
  the reduction — never an origin-valued placeholder. How a reading reaches a
  face changed entirely — see **Behaviour** below.
- **New `FaceKeypoints`**, an engine-owned five-point set in image-normalized,
  top-left coordinates. `left_eye` / `right_eye` are the `leftPupil` /
  `rightPupil` centroid when Vision reports one, else the eye contour's;
  `nose_tip` is the `noseCrest` point (or `nose`, as fallback) farthest from the
  eye midpoint, which is the tip by construction and does not depend on
  Vision's undocumented point ordering; `mouth_left` / `mouth_right` are the
  `outerLips` contour's minimum-x and maximum-x points, ties broken on `y`.
  All five must be derivable or the whole set is `None`. `points()` returns them
  in canonical alignment order. Cropping, alignment and embedding stay the
  caller's business — the engine produces geometry and never an identity.
- **`AnalyzeOptions` keeps eight sections and loses eleven.** `face_capture`,
  `face_rectangles`, `face_landmarks`, `text`, `body_pose`, `hand_pose`,
  `animal_pose`, `body_pose_3d`, `barcodes`, `person_instance_masks` and
  `person_segmentation_masks` moved to the options type of the entry point that
  reads them. The per-request options structs themselves are unchanged.
  **Migrating a serialized config:** one that still names the eleven parses as
  before and those keys are ignored, exactly as any other unknown key is on
  every options type in this crate — so their values must be moved to the new
  options types by hand, or the entry points that read them run on defaults.
  The compile-time signal is the API break: all eleven accessors (`text()`,
  `face_capture()`, …) are gone, so code that read one fails to build and names
  the section it lost.
- **New composed options**, following the existing section-per-subsystem idiom:
  `AppleVisionFaceOptions` (`rectangles` / `capture` / `keypoints`),
  `AppleVisionBodyPoserOptions` (`pose_2d` / `pose_3d`),
  `AppleVisionPersonMaskerOptions` (`instances` / `segmentation`), plus
  `AppleVisionFaceKeypointsOptions` for the reduction's own confidence floor.
- **`conformance` is recast per entry point.** `assert_contract` and
  `assert_refuses_invalid` now cover the core bundle only; every other
  capability has its own assertion over its own single type
  (`assert_text_accepts`, `assert_face_accepts`, `assert_body_pose_accepts`,
  `assert_person_instance_mask_refusals`, …). Coverage does not shrink — the
  old bundle-wide assertions are redistributed, and the text provenance pair,
  the keypoint reduction, and the per-entry non-macOS stubs are new.

### Behaviour

- **The four pose extractors carry cumulative per-call joint, attempt and
  name-byte budgets.** 2-D body, 3-D body, hand and animal pose each cap the
  joints one call may walk, the joints it may emit, and the joint-name bytes it
  may retain, summed across every observation in the frame — where before only
  the per-observation joint dictionary was capped, and the two caps composed
  into 4096 observations × 256 joints of names. A pose that cannot fit the
  remainder is dropped WHOLE and extraction stops there; no pose is truncated to
  fit. Hardening of pre-existing behaviour: a real frame is a couple of subjects
  at ~20 joints each, orders of magnitude below every one of the three
  ceilings.
- **The per-frame mask budgets are now per call.** `instance_masks` and
  `segmentation_masks` are separate Vision passes and each charges its own
  count / cumulative-bytes / generation-attempt ceiling, where the single-pass
  engine shared one budget across both mask surfaces. That is strictly more
  permissive; a caller needing the old cumulative ceiling imposes it above this
  crate.
- **Every entry point enforces the 64 MiB input ceiling** and the Objective-C
  exception barrier, not just the analyzer, and each gained a
  `log_request_revisions` diagnostic (feature `tracing`) for the requests it
  owns.
- **A face's readings reach it by observation identity, and the overlap join is
  gone.** The face-rectangles pass now runs FIRST and alone; its observations are
  then set as the `inputFaceObservations` of the capture-quality and landmarks
  requests, through Vision's own `VNFaceObservationAccepting` protocol. Those
  requests process exactly the faces they were handed and return them enriched,
  each carrying the `VNObservation.uuid` it was given — and a reading is seated
  by that uuid, so it arrives at the face Vision computed it for because the
  observation carrying it names that face. Attribution is a property of the
  mechanism rather than a conclusion drawn from geometry. Deleted with the join:
  the IoU ≥ 0.5 match floor, the global one-to-one assignment and its 65536-pair
  ceiling, and the engine-internal join rectangle the assignment ran on. Argmax
  overlap was never an ownership invariant — an annotating observation restricted
  to its maximum-IoU spine face need not belong to that face, and no floor could
  make it — so a face could wear a neighbour's `capture_quality` or `keypoints`
  with nothing downstream able to tell. **This can change which readings a face
  receives relative to 0.4.0**, in the direction of correctness: a face now wears
  the reading Vision computed for it, or none.
- **The handoff preserves observation identities, not their order — so the
  correspondence is keyed and verified, never assumed.** `VNFaceObservationAccepting`
  returns the same SET of observations, in an order of Vision's own choosing that
  varies from run to run on one unchanged image. Measured on this host across two
  independent 30-run samples of a 3-face frame: the returned uuid set matched the
  spine 30/30 both times, while the returned ORDER matched it in only 14/30 and
  15/30 of the capture-quality runs and 12/30 and 15/30 of the landmarks runs, with
  all six permutations of three elements observed. Reading either pass by array position
  would have mis-seated roughly half of all multi-face frames — every face carrying
  a real reading computed for one of its neighbours. The engine resolves each pass's
  uuids onto spine positions instead, refuses the pass unless that resolution is a
  bijection, and reduces in SPINE order so that which face loses its reduction under
  the per-frame landmark budgets depends on the image alone, not on the order Vision
  happened to return.
- **A face detection is two `performRequests` on one image, not one.** The spine
  must exist before the other two requests can be fed, so the three face passes
  no longer run in a single batch. The two annotating requests still run
  together, in one perform.
- **An annotating face pass annotates only when its results correspond to the
  spine.** Each pass is refused independently on four conditions: no results
  array, a length that differs from the spine's, a returned observation whose
  uuid string could not be read, or a uuid set that does not resolve one-to-one
  onto the spine's. Any of the four makes that ONE pass absent for every face;
  the other still annotates. With the default positive `min_capture_quality` a
  frame whose quality pass did not correspond therefore yields no faces at all;
  a caller who wants the faces anyway sets `min_capture_quality` to 0.0 and gets
  them with both annotations absent. The returned observation's `boundingBox` is
  **not** compared: the uuid is the identity token, so a box check on top of it
  is redundant where Vision returns the box unchanged (measured bit-identical,
  60/60 pass-reads) and wrongly fail-closed if a future Vision refined a box it
  re-examined.
- **A caught Objective-C exception can no longer replay an earlier frame.** The
  exception barrier turned a raising perform into a bare `Ok`, so a caller could
  not tell a completed perform from an aborted one and read `results` off the
  request either way. A `VNRequest` is retained across calls and Vision gives no
  clearing postcondition for a request it did not process, so those `results`
  may still describe the last SUCCESSFUL call — and in the face fusion that
  would have made the previous frame's faces this frame's spine, handed verbatim
  to the annotating passes, which preserve their uuids: the identity check would
  have seen a valid bijection because the entire identity universe was stale
  together. A perform now reports whether it ran, and request state is read on
  exactly one condition — this call's own perform completed. A raise costs THIS
  frame's detections (an empty `Vec`) or THIS frame's face annotations (absent at
  every seat), which is what the barrier always claimed it cost. Two further
  cases in the same class: `FaceDetector::detect` performs the annotating passes
  only when BOTH took this call's input observations, because a face request
  performed with a nil `inputFaceObservations` runs its own face detection and
  returns faces the spine never saw; and the two input clears are now
  independently guarded, so one raising cannot leave the other request holding
  this frame's observations into the next call.
- **The four pose joint-dictionary readers no longer go through
  `NSDictionary::to_vecs()`.** The 2-D body, 3-D body, hand and animal paths now
  enumerate the joint dictionary bounded — `keys()` taken at one past
  `MAX_POSE_JOINTS` — and pair each joint name with the value found under it by
  keyed lookup, refusing the pose when the dictionary's self-reported count
  disagrees with what it actually enumerates. `to_vecs()` presents a safe
  surface over an unsafe bulk copy: it allocates two vectors sized to the
  FFI-reported `count`, fills them with the deprecated unbounded
  `getObjects:andKeys:` — which Apple's own header calls out as unsafe because
  it can overrun — and then `set_len`s both to that same count, so a malformed
  Vision dictionary could write past the allocations or expose uninitialised
  pointers before any Rust-side check could reject it. A joint-count guard in
  front of the call could not help, because it read the very number that was not
  to be believed. Keyed lookup also retires the parallel-array assumption the
  old `zip` carried. This is a hardening of pre-existing behaviour, not a
  contract change: a sound dictionary reads exactly as before, and over the cap
  the pose is still DROPPED rather than truncated.


Attempt accounting now precedes every rejection branch it guards.

### Fixed

- **The per-frame mask attempt budget is charged at each walk step's entry**,
  not after the gates that can skip the step. The charge used to sit below the
  `u32::try_from` narrowing in the instance walk and below the confidence gate
  in both mask extractors, so an adversarial result set bought unmetered work
  under a ceiling that claimed to bound it: up to
  `MAX_NESTED_INSTANCES_PER_OBSERVATION` (64) index visits ×
  `MAX_VISION_RESULTS_PER_FRAME` (4096) observations = 262,144 `NSIndexSet`
  traversals, and 4096 observation visits per extractor, all against a 1,024
  ceiling. `MAX_TOTAL_MASK_ATTEMPTS_PER_FRAME` now bounds the walk itself.
- **A face-landmark region visit is charged one unit before it can be
  refused.** A region Vision did not report, an empty region, an over-cap
  `pointCount`, and a null point buffer each returned without charging, so 13
  named regions × 4096 observations = 53,248 region visits moved neither
  budget. That total stayed under `MAX_FACE_LANDMARK_ATTEMPTS_PER_FRAME` only
  by arithmetic accident; the ceiling now bounds the walk by construction. The
  visit unit is a floor on a region refused before it walks anything, never a
  surcharge on one that walks: the point walk is sized against the budget as it
  stood before the visit and only the balance is charged, so a region that
  walks costs exactly the points it walks and the frame's point cap falls
  exactly where it fell before.
- **A configured `max_instances_per_observation` of zero no longer reads an
  instance index it will only reject.** The instance walk short-circuits before
  `allInstances` / `firstIndex`, and its single advancement site is now the top
  of each iteration, so no index beyond the per-observation cap is ever
  fetched.
- **A pose joint entry is charged as it is walked, inside the joint dictionary
  reader.** The charge used to be one bulk `charge_attempts(pairs.len())` after
  the read had returned, so it never ran on the read's own rejection paths: a
  dictionary reporting `MAX_POSE_JOINTS` (256) entries and enumerating one
  fewer was allocated for, enumerated, and keyed-looked-up entry by entry, and
  the refusal that followed cost nothing — 256 entry walks × 4096 observations
  = 1,048,576 walks against an 8192-attempt ceiling that never moved. The
  reader now takes the budget and charges one unit per entry, before that
  entry's keyed lookup, and reports budget exhaustion distinctly from
  malformation: a malformed dictionary drops its own pose and the frame
  continues, an exhausted budget stops the extraction. The
  `reported > max_entries` refusal is decided before the enumeration begins, so
  it still walks nothing and charges nothing.

These are resource-accounting fixes: for conforming Vision output the emitted
detections, the emission budgets, and every `try_new` call are unchanged — a
real frame reaches neither ceiling, and a conforming joint dictionary costs
exactly the entries it enumerates, which is what the bulk charge took. What
changes is that a corrupted or adversarial observation set can no longer run a
rejection path for free.

- **A JPEG's SOF marker can no longer buy an oversized Vision decode.**
  `MAX_INPUT_IMAGE_BYTES` (R18) already caps the *compressed* input every
  entry point accepts, but a small JPEG could still declare gigantic
  *decoded* dimensions in its SOF marker — Vision / ImageIO allocates
  buffers proportional to `width × height` once it decodes the frame,
  before any downstream cap in this crate runs. `with_image` — the one
  door every entry point's `NSData::with_bytes` goes through — now walks
  the marker segments, allocation-free, to the first SOF and refuses
  anything declaring more than `MAX_DECODED_IMAGE_BYTES` (512 MiB) once
  decoded. The walk is defensive against truncated input, a missing SOF,
  and a forged length field: every exit is a structured refusal, never a
  panic or an out-of-bounds read. The byte budget is precision-aware —
  SOF1/SOF3 and the other extended/lossless markers permit sample
  precision above 8 bits, and ImageIO decodes those at double the
  baseline byte rate (confirmed against real ImageIO), so any precision
  above 8 charges the wider rate rather than under-counting by 2×. A SOF
  declaring a zero width or height is refused outright rather than
  costed at zero decoded bytes: JPEG permits a baseline SOF to defer its
  real height to a later DNL marker, which this preflight — stopping at
  the first SOF, never reading into entropy-coded scan data — cannot see,
  so an unreadable dimension is refused rather than treated as small. A
  DHP marker (hierarchical JPEG, ITU-T T.81 Annex J) is refused outright
  for the same reason: DHP declares the *completed* hierarchical image's
  dimensions ahead of a sequence of SOF-delimited frames whose first
  member can be small, so trusting only the first SOF once a DHP has been
  seen would miss the real, larger completed size. Tracked as #2, the one
  item PR #1 (R18) deferred.

### Internal

- `MaskBudget::charge_walk_step`, `charge_landmark_region_visit`,
  `charge_landmark_points` and `PoseBudget::charge_joint_visit` are the only
  places any attempt budget is charged. Each fuses its ceiling test with its
  charge, so a walk step cannot reach a rejection branch without having paid,
  and a refusal charges nothing.
- The pose joint-dictionary reader is `read_pose_joints` (was
  `bounded_dictionary_pairs`) and returns `PoseJoints::{Read, Malformed,
  Exhausted}` rather than an `Option`, because the two refusals mean opposite
  things to the caller: skip this observation, or stop the frame.

**Semver.** This breaks a published API — 0.4.0 is on crates.io — so it rides
the next breaking line (0.5.0). The version is not bumped here; the release
stamp is its own commit, matching the 0.3.0 and 0.4.0 precedent.

## 0.4.0 — 2026-08-22

Face-pose angles and capture quality stop pretending "not measured" is
"measured at zero."

### Breaking

- **`FaceDetection::try_new`'s `roll` / `yaw` / `pitch` become `Option<f32>`.**
  Vision reports each pose angle independently and optionally — availability
  differs by OS version and by detection path, and some faces arrive with
  none of the three computed. The engine previously collapsed that absence
  with `unwrap_or(0.0)`, so "Vision never computed this angle" and "Vision
  measured a level head" were both written as `0.0` and could not be told
  apart downstream — a consumer filtering "pitched down more than 20°"
  wrongly excluded a 30°-down face whose pitch was simply never computed.
  `Some(0.0)` now means a head Vision actually measured as level; `None`
  means Vision did not compute that angle.
- `extract_faces` (the Vision face-rectangles pass) carries the absence
  through to the contract seat instead of defaulting it away.
- `conformance::assert_faces_accept` follows the seat: it passes
  `Option<f32>` for every angle and gains two canonical cases — a face with
  no angles computed at all, and a face mixing a genuinely-level `Some(0.0)`
  roll with an absent yaw on the same detection.
- `tests/common::Face`, the outside vocabulary, stores the three angles as
  `Option<f32>` and round-trips the absence. `src/tests/reference.rs`'s
  `mediaschema`-backed vocabulary cannot: `mediaschema` 0.2.1 has no seat for
  the absence yet, so that one adapter collapses `None` to `0.0` at the
  boundary — a limitation of the pinned dependency, not a reopening of this
  crate's loss. `mediaschema` / `mediagraph` adopt the `Option` shape in
  their own knife once this publishes.
- **`FaceDetection::try_new`'s `capture_quality` becomes `Option<f32>`** —
  the same collapse, found in the same #18 census, fixed in the same window
  (#20). `sanitize_capture_quality` no longer maps a nil Vision reading to
  `Some(0.0)`, and `matched_capture_quality` no longer annotates a face the
  capture-quality pass never covered with `0.0`; both now produce `None`.
  `Some(0.0)` means Vision measured this face's capture quality and found it
  terrible; `None` means Vision never measured it, whether the raw reading
  was nil or no capture-quality observation overlapped the face's box (a
  join-miss). The two were previously indistinguishable downstream — a
  consumer filtering "quality below X" could not tell a genuinely
  zero-scored face from one the quality pass skipped entirely.
- `extract_faces`'s `min_capture_quality` filter keeps its prior observable
  behaviour: an unmeasured face still compares as `0.0` against the
  threshold, so the default (0.1) still drops it and `min_capture_quality
  == 0.0` still keeps it. What changes is what a face that DOES clear the
  filter unmeasured now carries to the contract seat: `None`, not
  `Some(0.0)`.
- `conformance::assert_faces_accept` follows the seat: it passes
  `Option<f32>` for capture quality and gains an unmatched (`None`) case
  plus a mixed case — a measured-and-terrible (`Some(0.0)`) face and an
  unmatched (`None`) face built in the same detection set, proving the two
  remain independently representable.
- `tests/common::Face` stores `capture_quality` as `Option<f32>` and
  round-trips the absence; `src/tests/reference.rs`'s `mediaschema`-backed
  adapter collapses `None` to `0.0` at the same pinned-dependency boundary
  as the angles, for the same reason.

**Semver.** This breaks a published API — 0.3.0 is on crates.io — so it
rides the next breaking line (0.4.0). The version is not bumped here; the
release stamp is its own commit, matching the 0.3.0 precedent.

## 0.3.0 — 2026-08-22

The joint seats stop pretending the four skeletons are one.

### Breaking

- **The `Detections` bundle names four joint types where it named two.**
  `BodyPoseJoint` and `BodyPose3DJoint` give way to `BodyJoint`, `HandJoint`,
  `AnimalJoint` and `Body3Joint`, and every pose seat binds its own: body poses
  collect `BodyJoint`, hand poses `HandJoint`, animal poses `AnimalJoint`, 3-D
  poses `Body3Joint`. The old single 2-D seat asserted an identity that does not
  exist — Apple names a different joint roster for each skeleton — and so forced
  a vocabulary that models them as three types to collapse them into one. The
  compile-time same-source guarantee is untouched *within* a skeleton family and
  gone across families, which is where it never belonged.
- **New bundle seat: `AnimalPoseDetection`.** Animal 2-D poses had been reusing
  `BodyPoseDetection`'s type; they get their own seat over the same
  `BodyPoseDetection` trait — one trait because the payload is one, two seats
  because the joints are two. `Analysis::animal_body_poses` and its four
  accessors are typed `D::AnimalPoseDetection`.
- **`Detections` therefore names twenty-two output types, up from nineteen.**
  The per-part trait set is unchanged at nineteen: no trait was added, renamed,
  or reshaped — only the bundle's seats and the equalities between them moved.

Migrating a vocabulary that already models one joint type per skeleton is a set
of renames. A vocabulary with a single joint type names it in all three 2-D
seats, names one pose type in both 2-D pose seats, and keeps compiling: the
contract still *permits* the identity, it merely stops *imposing* it. The
reference implementation in `src/tests/reference.rs` is exactly that case.

**Semver.** This breaks a published API — 0.2.0 is on crates.io — so it rides a
**0.3.0**. The version is not bumped here; the release stamp is its own commit.

### Changed

- `conformance::assert_poses_accept` exercises the four joint seats one by one,
  and `assert_coordinate_refusals` now checks all three 2-D seats — a validating
  vocabulary that guards only one joint type hears about the other two. Both
  panic with the seat that refused, not just the trait.
- `tests/common`, the vocabulary written from outside the crate, names four
  genuinely distinct joint types, so the decoupling is compiled rather than
  merely asserted.

### Unchanged

Engine behaviour is preserved verbatim: the same Vision passes, the same
filtering, the same joint sort, the same eighteen `Analysis` slots. Only which
type each joint is built into changed.

## 0.2.0 — 2026-08-20

The engine stops assembling and stops depending.

### Breaking

- **`analyze_keyframe` is generic over an output vocabulary and returns
  detections, not an aggregate.**
  `analyze_keyframe(scene_id, keyframe_id, pts, dimensions, extractor, jpeg)`
  → `analyze_keyframe::<D: Detections>(jpeg, &AnalyzeOptions)`. The five
  carrier parameters were never read — they were moved verbatim into the
  aggregate the engine built — so they are gone along with the aggregate. The
  result is `Analysis<D>`: eighteen flat slots the caller composes into
  whatever record it stores.
- **New: the `Detections` contract.** One bundle trait naming nineteen output
  types, each with its own per-part trait (`BoundingBox`, `FaceDetection`,
  `DocumentSegment`, …). Every constructor seat is a primitive (`f32`, `u32`,
  `usize`, `&str`, `&[u8]`, tuples) or an engine-owned enum, so no foreign type
  crosses the boundary. Associated-type bounds make a mismatched bundle a
  compile error.
- **The three media dependencies are gone.** `mediaschema`, `mediaframe`, and
  `mediatime` leave `[dependencies]` entirely; `mediaschema` and `mediaframe`
  return as **dev**-dependencies for the reference implementation in
  `src/tests/reference.rs`. `bytes` leaves too — mask payloads cross the seam
  as `&[u8]`.
- **`AnalyzeError` replaces the borrowed error record**, with
  `AnalyzeErrorKind::{RequestFailed, Unsupported}` in place of the two
  `ErrorCode` variants. It implements `Display` and `std::error::Error`, so
  callers propagate it with `?` instead of reassembling a string from `code()`
  and `message()`.
- **`ServiceOptions` is now `AnalyzeOptions`**, passed per call rather than
  stored. `VisionAnalyzer::new` takes `&AnalyzeOptions` and consumes exactly
  one knob — `maximum_hand_count`, which Apple bakes into the retained
  request — so the analyzer holds no configuration of its own.
- **Engine-owned enums.** `Chirality` and `HeightEstimation` replace the
  imported handedness and height-estimation vocabularies.
- **`VisionAnalyzer::log_request_revisions` is public** and no longer takes
  service/worker parameters. It was dead code annotated as being called from a
  block that does not exist.

### Added

- `avanalyze::conformance`: assertion families an implementor runs to prove
  their vocabulary fits. `assert_contract` is the hard family (every value the
  engine can emit is accepted, in the argument order the engine uses);
  `assert_refuses_invalid` is the optional family for vocabularies that
  validate. The split is deliberate — the engine filters before it constructs,
  so a vocabulary that stores raw values is legal.
- `DEFAULT_*` associated constants on every options type, single-sourced with
  `new()` and with the serde defaults.
- `tests/common`: a vocabulary implemented from **outside** the crate, which is
  the only way to prove the contract is open (the orphan rule lets a crate
  implement its own traits for anyone's types, so the in-crate reference
  implementation cannot show it).

### Fixed

- **Six options types were mandatory-in-full when deserialized.** The saliency,
  horizon, document-segmentation, aesthetics, person-instance-mask and
  person-segmentation options carried no field-level `serde(default)`, so a
  config that named one knob in such a section — `{"attention_saliency":
  {"max_regions": 4}}` — failed on the field it did *not* name instead of
  filling that field in. Every field now defaults from the same function its
  `DEFAULT_*` constant reads, which is what the `DEFAULT_*` entry above already
  claimed for the whole set.
- **No panic path remains.** The two `expect`s on the horizon sentinel are
  gone: a vocabulary that refuses `try_new(0.0, 0.0)` now costs the horizon
  slot, not the worker thread.
- The keyframe-construction failure mode disappeared with the aggregate — the
  error surface is three paths on Apple targets and one off them.
- Manifest and documentation now describe the crate that exists: the git
  dependency that was never a git dependency, the re-export module that never
  existed, and the changelog that still described a 2022 template are all gone.

### Unchanged

Engine behaviour is preserved verbatim: the per-frame resource budgets, the
IoU ≥ 0.5 join between the two Vision face passes, all three coordinate
conventions, the per-field non-finite policy, the joint sort, the nested
exception barriers, the pinned request revisions, and the silent-refusal
policy.
