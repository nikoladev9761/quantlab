"""Deterministic calibration & wiki.test.raw KLD text sets shared across profiler and codecs."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Rich multi-domain seed paragraphs used to construct long-form (>=2048 char) diverse offline
# calibration passages when neither /data/calib_default.txt nor HF wikitext-2-raw-v1 is available.
_OFFLINE_CALIB_PARAGRAPHS: tuple[str, ...] = (
    (
        "In numerical linear algebra, the singular value decomposition factors any real or complex "
        "matrix A of dimension m by n into orthogonal matrices U and V and a diagonal matrix Sigma "
        "of non-negative singular values. Low-rank approximations truncated to the top k singular "
        "values minimize both the spectral norm and the Frobenius norm error by the Eckart-Young "
        "theorem. When conditioning numbers grow large in ill-posed inverse problems, Tikhonov "
        "regularization shifts small singular values away from zero so least-squares solutions "
        "remain stable under floating-point rounding and measurement noise."
    ),
    (
        "Modern compiler middle-ends represent control flow and data dependencies in static single "
        "assignment form, where every virtual register is defined at exactly one program point and "
        "phi nodes merge values at dominance frontiers. Sparse conditional constant propagation "
        "simultaneously folds arithmetic expressions and eliminates unreachable branches in a single "
        "lattice fixpoint iteration. Downstream register allocators build interference graphs or "
        "linear-scan live intervals to assign physical registers while minimizing spill-code traffic "
        "to stack slots inside inner loops."
    ),
    (
        "def binary_search_lower_bound(values: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(values)\n"
        "    while lo < hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if values[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "Invariant: every element strictly before index lo is strictly less than target, and every "
        "element at or after index hi is greater than or equal to target. Because hi - lo decreases "
        "strictly on every iteration, termination is guaranteed in O(log n) comparisons without "
        "signed integer overflow."
    ),
    (
        "SELECT d.department_name, COUNT(e.employee_id) AS headcount, AVG(e.salary) AS mean_salary "
        "FROM departments d LEFT JOIN employees e ON e.department_id = d.department_id "
        "WHERE d.active = TRUE GROUP BY d.department_name HAVING COUNT(e.employee_id) >= 5 "
        "ORDER BY mean_salary DESC LIMIT 20;\n"
        "Relational query optimizers estimate join cardinalities from column histograms and "
        "multi-column correlation statistics, selecting between nested-loop, hash, and sort-merge "
        "physical operators based on memory work buffers and available B-tree index orderings."
    ),
    (
        "Classical thermodynamics connects macroscopic observables such as internal energy, "
        "enthalpy, Helmholtz free energy, and Gibbs free energy through Legendre transformations "
        "of the fundamental entropy relation. The second law dictates that the total entropy of an "
        "isolated system never decreases, bounding the thermal efficiency of any reversible heat "
        "engine operating between hot and cold reservoirs to the Carnot limit 1 - T_c / T_h. "
        "Statistical mechanics derives these laws from microcanonical ensembles by counting "
        "accessible quantum microstates compatible with conserved macroscopic quantities."
    ),
    (
        "In cellular biochemistry, oxidative phosphorylation couples electron transport along inner "
        "mitochondrial membrane complexes I through IV to the active pumping of protons into the "
        "intermembrane space. The resulting electrochemical proton-motive force drives ATP synthase, "
        "a rotary molecular motor that phosphorylates adenosine diphosphate into adenosine "
        "triphosphate. Uncoupling proteins dissipate this gradient as heat in brown adipose tissue, "
        "illustrating how bioenergetic regulation balances metabolic flux with thermogenesis."
    ),
    (
        "Cardiovascular physiology regulates mean arterial pressure through rapid baroreceptor "
        "reflex arcs in the carotid sinus and aortic arch alongside slower renal-hormonal control "
        "via the renin-angiotensin-aldosterone system. Acute decreases in intravascular volume "
        "trigger sympathetic vasoconstriction, increased heart rate, and enhanced myocardial "
        "contractility to preserve cerebral and coronary perfusion. Chronic elevation of systemic "
        "vascular resistance promotes left ventricular hypertrophy and arterial stiffening."
    ),
    (
        "Constitutional adjudication distinguishes between facial challenges asserting that a "
        "statute is invalid in all conceivable applications and as-applied challenges targeting "
        "specific enforcement contexts. Courts apply tiered standards of scrutiny—rational basis, "
        "intermediate scrutiny, or strict scrutiny—depending on whether legislation burdens a "
        "fundamental right or classifies along suspect categories. Procedural due process requires "
        "notice and a meaningful opportunity to be heard proportionate to the private interest at stake."
    ),
    (
        "Macroeconomic central banks conduct monetary policy primarily by steering short-term "
        "interbank interest rates through open-market operations, standing repo facilities, and "
        "interest paid on reserve balances. When nominal policy rates approach the effective lower "
        "bound during severe recessions, authorities may deploy forward guidance and large-scale "
        "asset purchases to compress term premia along the yield curve. Credible inflation targeting "
        "anchors long-run expectations and dampens wage-price feedback spirals."
    ),
    (
        "In corporate finance, the weighted average cost of capital blends the after-tax yield on "
        "debt with the required return on equity estimated via factor models such as CAPM or "
        "Fama-French specifications. Discounted cash flow valuation projects unlevered free cash "
        "flows across an explicit forecast horizon plus a terminal value grounded in sustainable "
        "reinvestment rates and return on invested capital. Capital structure decisions weigh "
        "interest tax shields against expected financial distress and agency costs."
    ),
    (
        "Quantum mechanics represents pure physical states as unit rays in a complex separable "
        "Hilbert space and observable quantities as self-adjoint linear operators. Time evolution "
        "of an isolated system obeys the unitary Schrodinger equation generated by the Hamiltonian "
        "operator, while projective measurements collapse superpositions onto eigenstates with "
        "probabilities given by the Born rule. Non-commuting observables satisfy Robertson-Heisenberg "
        "uncertainty bounds that constrain simultaneous preparation of sharp conjugate distributions."
    ),
    (
        "Template metaprogramming and move semantics in modern C++ enable zero-overhead abstractions "
        "that transfer ownership of heap buffers without deep copies. RAII wrappers bind resource "
        "lifetimes deterministically to lexical scope so file descriptors, mutex locks, and device "
        "allocations are released even when exceptions unwind the call stack. Cache-conscious data "
        "layouts such as structure-of-arrays improve SIMD vectorization and hardware prefetch accuracy."
    ),
    (
        "Maritime trade across the Indian Ocean during the medieval period relied on predictable "
        "seasonal monsoon winds that reversed direction between winter and summer. Merchant guilds "
        "in Gujarat, Aden, Kilwa, and Malacca coordinated credit instruments, weight standards, and "
        "warehousing networks spanning thousands of nautical miles. Navigational treatises combined "
        "stellar altitude sightings with coastal depth soundings to chart safe passages through "
        "coral archipelagos and tidal straits."
    ),
    (
        "Formal propositional and first-order predicate logic distinguish syntactic derivability "
        "within a deductive calculus from semantic entailment across all relational structures. "
        "Godel's completeness theorem establishes that every semantically valid first-order formula "
        "possesses a finite proof, whereas his first incompleteness theorem shows that no consistent, "
        "effectively axiomatized theory capable of expressing elementary arithmetic can decide every "
        "arithmetical statement. Automated SAT solvers combine conflict-driven clause learning with "
        "watched-literal unit propagation to solve industrial verification benchmarks."
    ),
    (
        "Organic transition-metal catalysis uses palladium, rhodium, and nickel complexes to forge "
        "carbon-carbon and carbon-heteroatom bonds under mild conditions. Catalytic cycles typically "
        "proceed through oxidative addition of an aryl halide, transmetallation with an organoboron "
        "or organozinc reagent, and reductive elimination regenerating the active zero-valent metal. "
        "Bulky electron-rich phosphine ligands accelerate challenging steps and suppress beta-hydride "
        "elimination side pathways."
    ),
    (
        "Distributed storage engines achieve durability and linearizable reads across unreliable "
        "commodity nodes using Raft or Paxos state-machine replication. Write-ahead logs append "
        "mutation records sequentially before acknowledging quorum commits, while log-structured "
        "merge trees buffer random updates in sorted memory tables and compact immutable SSTables "
        "in the background. Bloom filters attached to each SSTable avoid unnecessary disk seeks for "
        "non-existent keys."
    ),
    (
        "Discrete-time digital signal processing samples continuous bandlimited waveforms above the "
        "Nyquist rate to prevent spectral aliasing. Finite impulse response filters guarantee "
        "bounded-input bounded-output stability and exact linear phase when impulse coefficients are "
        "symmetric, whereas infinite impulse response filters achieve steeper roll-off with fewer "
        "multiply-accumulate operations at the cost of non-linear phase distortion. Fast Fourier "
        "transforms factor DFT matrices recursively to compute spectra in O(N log N) arithmetic."
    ),
    (
        "In evolutionary ecology, island biogeography models species richness as a dynamic balance "
        "between immigration from mainland source pools and local extinction driven by demographic "
        "stochasticity and habitat area constraints. Larger islands close to continental shelves "
        "sustain higher equilibrium diversity than small remote atolls. Trophic cascades demonstrate "
        "how removing apex predators can restructure herbivore populations, primary productivity, "
        "and nutrient cycling across entire watersheds."
    ),
    (
        "Architectural acoustics balances early lateral reflections that enhance speech clarity and "
        "musical envelopment against late diffuse reverberation time characterized by Sabine's "
        "formula. Porous mineral absorbers dissipate high-frequency acoustic energy through viscous "
        "friction in air pores, while Helmholtz resonators and panel traps attenuate low-frequency "
        "standing room modes. Concert halls employ stepped canopies and diffusive wood reliefs to "
        "distribute sound evenly across balconies and orchestra seating."
    ),
    (
        "Bayesian statistical inference updates prior beliefs over model parameters into posterior "
        "distributions proportional to the product of prior density and observed data likelihood. "
        "Hierarchical models share statistical strength across related groups via partial pooling, "
        "shrinking noisy small-sample estimates toward population hyperpriors. When closed-form "
        "conjugate updates are unavailable, Hamiltonian Monte Carlo exploits gradient geometry to "
        "explore high-dimensional parameter spaces far more efficiently than random-walk proposals."
    ),
    (
        "Solid-state semiconductor physics explains electrical conductivity through energy band "
        "structures formed by periodic crystal potentials. Doping silicon with pentavalent donors "
        "or trivalent acceptors shifts the Fermi level and controls majority carrier concentrations "
        "across p-n junctions. Field-effect transistors modulate channel inversion layers via gate "
        "dielectric capacitance, scaling switching density while managing subthreshold leakage and "
        "short-channel drain-induced barrier lowering."
    ),
    (
        "In probability theory, concentration inequalities such as Hoeffding, Bernstein, and "
        "McDiarmid bounds quantify how tightly empirical averages cluster around expectations for "
        "finite sample sizes. Empirical-Bernstein bounds replace unknown population variance with "
        "observed sample variance plus a range penalty, yielding sharper confidence intervals when "
        "data exhibit low variance. Martingale stopping arguments extend these guarantees to "
        "sequential testing protocols without inflating familywise Type I error rates."
    ),
    (
        "Atmospheric general circulation models discretize the primitive equations of fluid motion, "
        "thermodynamics, and radiative transfer on spherical grids coupled to ocean mixed layers. "
        "Coriolis forces deflect poleward and equatorward air masses to organize Hadley, Ferrel, "
        "and polar cells alongside mid-latitude baroclinic jet streams. Sub-grid parameterizations "
        "represent moist convection, boundary-layer turbulence, and cloud microphysics that govern "
        "planetary albedo and hydrological extremes."
    ),
    (
        "Public-key cryptography builds asymmetric encryption and digital signatures from hard "
        "algebraic problems such as elliptic-curve discrete logarithms and structured lattice "
        "reduction. Ed25519 signs messages deterministically over Curve25519 using twisted Edwards "
        "coordinates that admit complete, constant-time addition formulas resistant to timing side "
        "channels. Authenticated encryption modes like AES-GCM and ChaCha20-Poly1305 pair stream "
        "confidentiality with universal-hash integrity tags."
    ),
)

# Disjoint reference paragraphs for offline KLD evaluation (distinct prose & vocabulary from calib)
_OFFLINE_KLD_PARAGRAPHS: tuple[str, ...] = (
    (
        "Astronomical navigation across open oceans depended for centuries on accurate lunar-distance "
        "tables and marine chronometers capable of holding Greenwich time despite rolling decks and "
        "tropical humidity. John Harrison's H4 sea watch introduced temperature-compensated balance "
        "springs and low-friction escapements that reduced longitude errors from hundreds of miles "
        "to only a few nautical miles after multi-month Atlantic crossings."
    ),
    (
        "Geotechnical engineers evaluate slope stability and foundation bearing capacity by measuring "
        "pore-water pressure, effective stress, and shear strength parameters in triaxial compression "
        "cells. Saturated loose sands subjected to cyclic seismic loading can experience rapid "
        "liquefaction when excess pore pressure equals overburden stress, causing ground lateral "
        "spreading and differential settlement beneath bridge piers."
    ),
    (
        "Medieval manuscript illumination combined parchment preparation, oak-gall ink chemistry, "
        "and mineral pigments such as ultramarine ground from Afghan lapis lazuli, cinnabar red, "
        "and burnished gold leaf over gesso grounds. Scriptoria divided labor among scribes, "
        "rubricators, and miniaturists working on unbound bifolia gathered into quires before "
        "sewing onto leather thongs and oak boards."
    ),
    (
        "Plant vascular transport moves water and dissolved minerals upward through lignified xylem "
        "vessels under negative hydrostatic tension generated by stomatal transpiration in leaves. "
        "Simultaneously, phloem sieve-tube elements translocate sucrose and signaling peptides from "
        "photosynthetic source tissues to roots, fruits, and meristematic sinks via osmotically "
        "driven pressure-flow gradients."
    ),
    (
        "High-voltage direct-current transmission lines interconnect asynchronous regional power "
        "grids and carry offshore wind generation beneath seabeds where alternating-current cable "
        "capacitance would otherwise consume excessive reactive power. Modular multilevel converters "
        "synthesize low-harmonic waveforms using hundreds of switched submodule capacitors while "
        "providing independent active and reactive power regulation at converter stations."
    ),
    (
        "Comparative linguistics reconstructs unattested proto-languages by identifying regular "
        "phonological correspondences across cognate vocabularies rather than superficial chance "
        "resemblances. Grimm's Law and Verner's Law demonstrated how systematic consonant shifts and "
        "accent placement separated Germanic branches from other Indo-European descendants while "
        "preserving underlying morphological patterns."
    ),
    (
        "Cryogenic electron microscopy vitrifies aqueous protein complexes in thin amorphous ice "
        "films by plunge-freezing grids into liquid ethane, preserving native conformations without "
        "crystallization. Direct electron detectors record multi-frame movies that software aligns "
        "to correct beam-induced specimen drift before classifying hundreds of thousands of noisy "
        "two-dimensional particle projections into near-atomic three-dimensional density maps."
    ),
    (
        "Hydraulic turbine design matches runner geometry to site head and volumetric discharge: "
        "impulse Pelton wheels harvest kinetic jets at steep alpine heads exceeding five hundred "
        "meters, radial-axial Francis turbines dominate medium-head reservoirs, and adjustable-blade "
        "Kaplan propellers maintain high part-load efficiency on low-head run-of-river installations "
        "while avoiding cavitation erosion along trailing edges."
    ),
)


def _pack_lines_into_passages(
    lines: Sequence[str],
    *,
    num_samples: int,
    target_chars: int = 2400,
) -> list[str]:
    """Pack raw text lines into long-form passages (~target_chars each) for full-length tokens."""
    cleaned = [ln.strip() for ln in lines if ln and ln.strip()]
    if not cleaned:
        return []
    total_chars = sum(len(s) for s in cleaned)
    # Preserve short synthetic test fixtures as-is when caller provided a tiny explicit file
    if total_chars < max(target_chars, num_samples * 128):
        return cleaned[:num_samples]

    passages: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for ln in cleaned:
        buf.append(ln)
        buf_len += len(ln) + 2
        if buf_len >= target_chars:
            passages.append("\n\n".join(buf))
            buf.clear()
            buf_len = 0
            if len(passages) >= num_samples:
                break
    if buf and len(passages) < num_samples:
        passages.append("\n\n".join(buf))
    return passages[:num_samples]


def _build_offline_passages(
    paragraphs: Sequence[str],
    *,
    num_samples: int,
    target_chars: int = 2400,
) -> list[str]:
    """Deterministically compose diverse multi-paragraph offline passages (>= target_chars)."""
    n_p = len(paragraphs)
    out: list[str] = []
    # Stride coprime combinations across paragraphs so each passage mixes distinct topics
    strides = (1, 3, 5, 7, 11, 13)
    for i in range(num_samples):
        stride = strides[(i // n_p) % len(strides)]
        start = (i * 5 + (i // n_p) * 3) % n_p
        parts: list[str] = []
        total = 0
        k = 0
        while total < target_chars and k < n_p:
            p = paragraphs[(start + k * stride) % n_p]
            parts.append(p)
            total += len(p) + 2
            k += 1
        out.append("\n\n".join(parts))
    return out


def _try_fetch_wikitext_split(split: str, cache_path: Path | None) -> list[str] | None:
    """Attempt to load real wikitext-2-raw-v1 split via HF datasets and cache locally."""
    if os.environ.get("QUANTLAB_OFFLINE_CALIB") == "1":
        return None
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        lines = [str(row["text"]).strip() for row in ds if row.get("text") and str(row["text"]).strip()]
        if not lines:
            return None
        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_name(f".{cache_path.name}.part")
                tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
                tmp.replace(cache_path)
            except OSError:
                pass
        return lines
    except Exception:  # noqa: BLE001 - graceful offline fallback when datasets/network unavailable
        return None


def load_default_calibration_texts(
    *,
    num_samples: int = 128,
    data_dir: Path | None = None,
) -> list[str]:
    """Return 128+ diverse full-length calibration passages (cached /data, wikitext train, or offline)."""
    eff_n = max(1, int(num_samples))
    calib_file = (data_dir / "calib_default.txt") if data_dir is not None else None
    if calib_file is not None and calib_file.exists():
        lines = calib_file.read_text(encoding="utf-8").splitlines()
        packed = _pack_lines_into_passages(lines, num_samples=eff_n, target_chars=2400)
        if packed:
            return packed

    fetched = _try_fetch_wikitext_split("train", calib_file)
    if fetched:
        packed = _pack_lines_into_passages(fetched, num_samples=eff_n, target_chars=2400)
        if len(packed) >= eff_n:
            return packed[:eff_n]
        if packed:
            extra = _build_offline_passages(
                _OFFLINE_CALIB_PARAGRAPHS, num_samples=eff_n - len(packed), target_chars=2400
            )
            return packed + extra

    return _build_offline_passages(_OFFLINE_CALIB_PARAGRAPHS, num_samples=eff_n, target_chars=2400)


def load_kld_reference_texts(
    *,
    data_dir: Path | None = None,
    num_chunks: int = 16,
    chunk_chars: int = 2400,
) -> list[str]:
    """Return disjoint reference text chunks from wiki.test.raw (cached, fetched, or offline)."""
    eff_n = max(1, int(num_chunks))
    wiki_file = (data_dir / "wiki.test.raw") if data_dir is not None else None
    if wiki_file is not None and wiki_file.exists():
        raw = wiki_file.read_text(encoding="utf-8")
        chunks = [
            raw[i : i + chunk_chars].strip()
            for i in range(0, min(len(raw), eff_n * chunk_chars * 2), chunk_chars)
            if raw[i : i + chunk_chars].strip()
        ]
        if chunks:
            return chunks[:eff_n]

    fetched = _try_fetch_wikitext_split("test", wiki_file)
    if fetched:
        packed = _pack_lines_into_passages(fetched, num_samples=eff_n, target_chars=chunk_chars)
        if packed:
            return packed[:eff_n]

    return _build_offline_passages(_OFFLINE_KLD_PARAGRAPHS, num_samples=eff_n, target_chars=chunk_chars)


def tokenize_texts_with_llama_cpp(
    texts: Sequence[str],
    gguf_model_path: Path,
    *,
    llama_tokenize_bin: Path | None = None,
    cancel_token: Any | None = None,
    timeout_s: float | None = 120.0,
) -> list[list[int]] | None:
    """Tokenize texts via llama.cpp's llama-tokenize --ids for shared token_ids (§3.1)."""
    from quantlab_engine.scheduler.stage_proc import StageExecutionError, run_isolated_subprocess

    bin_path = llama_tokenize_bin
    if bin_path is None:
        llama_dir = Path(os.environ.get("QUANTLAB_LLAMA_DIR", "/opt/llama.cpp"))
        cand = llama_dir / "bin" / "llama-tokenize"
        if cand.exists():
            bin_path = cand
        else:
            found = shutil.which("llama-tokenize")
            bin_path = Path(found) if found else None
    if bin_path is None or not bin_path.exists() or not gguf_model_path.exists():
        return None

    out: list[list[int]] = []
    for txt in texts:
        try:
            proc = run_isolated_subprocess(
                [str(bin_path), "-m", str(gguf_model_path), "--ids", "--no-bos", "-p", txt],
                cancel_token=cancel_token,
                timeout_s=timeout_s,
            )
        except StageExecutionError:
            return None
        # llama-tokenize --ids prints "[id1, id2, ...]" on stdout
        raw = proc.stdout.strip()
        start = raw.find("[")
        end = raw.rfind("]")
        if start < 0 or end <= start:
            return None
        inner = raw[start + 1 : end].strip()
        if not inner:
            out.append([])
            continue
        try:
            ids = [int(tok.strip()) for tok in inner.split(",") if tok.strip()]
        except ValueError:
            return None
        out.append(ids)
    return out
