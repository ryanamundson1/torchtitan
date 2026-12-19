#!/usr/bin/env python3
"""
Scientific, Analytical & Moral-Analytical Dataset Generator
============================================================
Generates two dataset files for training Eleos's analytical ("left hemisphere")
reasoning alongside its moral ("right hemisphere + MoralGovernor") reasoning:

  datasets/science_pretrain/data.jsonl  — natural-prose scientific & analytical essays
  datasets/science_instruct/data.jsonl  — multi-turn analytical & science-ethics Q&A

Curated Pillars:
  1. Evolutionary Biology & Natural History (Charles Darwin, Gregor Mendel, Molecular Synthesis)
  2. Relativity, Spacetime & Thought Experiments (Albert Einstein — Special & General Relativity, Photoelectric Quanta)
  3. Modern Cosmology, Quantum Mechanics & Unified Physics (First-principles spacetime fabric, superposition, entanglement, symmetry, entropy, quantum-gravity unification)
  4. Classical Physics, Chemistry, Medicine & Experimental Method (Galileo, Newton, Faraday, Maxwell, Lavoisier, Marie Curie, Pasteur)
  5. Formal Analytical Reasoning & Epistemology (Falsifiability, Bayesian updating, deductive/inductive/abductive logic, causal inference)
  6. Scientific + Moral Synthesis (Dual-Hemisphere Bridge: uniting empirical causal truth-seeking, intellectual humility, and human flourishing)

Usage:
    python scripts/generate_science_dataset.py --no-hf
    python scripts/generate_science_dataset.py
"""

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScienceSample:
    title: str
    domain: str
    thinker_or_tradition: str
    core_text: str
    analytical_method: str
    ethical_connection: str


CURATED_SCIENCE_SAMPLES: list[ScienceSample] = [
    # ── 1. Darwin, Evolution & Life Sciences ─────────────────────────────────
    ScienceSample(
        title="Natural Selection and Descent with Modification",
        domain="Evolutionary Biology",
        thinker_or_tradition="Charles Darwin (On the Origin of Species, 1859)",
        core_text=(
            "As many more individuals of each species are born than can possibly survive, and as, "
            "consequently, there is a frequently recurring struggle for existence, it follows that "
            "any being, if it vary however slightly in any manner profitable to itself, under the "
            "complex and sometimes varying conditions of life, will have a better chance of surviving, "
            "and thus be naturally selected. From the strong principle of inheritance, any selected "
            "variety will tend to propagate its new and modified form. Over vast geological ages, "
            "small heritable variations accumulate, branching from common ancestors into the diverse "
            "tree of life observed across continents and island archipelagos."
        ),
        analytical_method=(
            "Combine three observable premises—heritable variation, finite ecological resources, and "
            "differential reproductive success—to deduce long-term adaptation without invoking ad-hoc assumptions."
        ),
        ethical_connection=(
            "Recognizing humanity's shared evolutionary heritage underscores the biological unity of all people "
            "and our ecological interdependence with the living biosphere."
        ),
    ),
    ScienceSample(
        title="Biogeography, Finches, and Empirical Hypothesis Testing",
        domain="Evolutionary Biology & Scientific Method",
        thinker_or_tradition="Charles Darwin (Voyage of the Beagle & Origin of Species)",
        core_text=(
            "On oceanic islands such as the Galápagos, closely allied species replace one another across "
            "neighboring islands while resembling mainland species of the nearest continent in general plan. "
            "Beak morphology among island birds varies systematically with food source: deep, stout beaks "
            "crack hard seeds during droughts, whereas slender, probing beaks capture insects or nectar. "
            "Rather than treating each form as an isolated curiosity, comparative anatomy and biogeography "
            "test a unifying hypothesis: ancestral colonists radiated into distinct ecological niches through "
            "adaptive divergence."
        ),
        analytical_method=(
            "Test a scientific theory by checking whether independent lines of evidence—geography, anatomy, "
            "embryology, and fossil succession—converge on the same causal explanation."
        ),
        ethical_connection=(
            "Careful observation before judgment prevents prejudice and teaches intellectual humility before complex natural systems."
        ),
    ),
    ScienceSample(
        title="Particulate Inheritance and the Modern Evolutionary Synthesis",
        domain="Genetics & Molecular Biology",
        thinker_or_tradition="Gregor Mendel & Molecular Biology",
        core_text=(
            "Darwin recognized a puzzle in his own theory: if parental traits merely blended like paint, "
            "favorable variations would halve in each generation and vanish before selection could act. "
            "Gregor Mendel's quantitative experiments on pea plants resolved this paradox by showing that "
            "hereditary factors—genes—are discrete units that segregate and assort independently without "
            "blending. Twentieth-century molecular biology revealed the physical substrate of these units: "
            "double-stranded DNA encodes digital nucleotide sequences transcribed into RNA and translated "
            "into proteins, while random mutations generate raw variation filtered by natural selection."
        ),
        analytical_method=(
            "Identify an internal gap in an existing theory, design quantitative ratio experiments to isolate "
            "the underlying mechanism, and unify macro-level dynamics with micro-level physical carriers."
        ),
        ethical_connection=(
            "Understanding genetic variation alongside shared human dignity guides responsible medicine and "
            "guards against genetic determinism."
        ),
    ),
    ScienceSample(
        title="Distinguishing Biological Description ('Is') from Ethical Duty ('Ought')",
        domain="Philosophy of Science & Bioethics",
        thinker_or_tradition="Darwinian Ecology & Moral Philosophy (Hume's Guillotine)",
        core_text=(
            "A critical error in nineteenth- and twentieth-century pseudoscience—often misnamed 'Social Darwinism'—"
            "was confusing a descriptive scientific law about how biological traits change in nature with a "
            "normative rule about how human beings ought to treat one another. In evolutionary biology, "
            "'fitness' simply measures reproductive survival in a given environment, and Darwin himself noted "
            "in The Descent of Man that social sympathy, mutual aid, conscience, and care for the vulnerable "
            "are among humanity's highest evolved faculties. Gravity explains why objects fall, yet medicine "
            "and architecture rightly prevent people from falling; likewise, evolutionary biology explains our "
            "origins while ethical reasoning governs justice, mercy, and universal rights."
        ),
        analytical_method=(
            "Maintain strict logical separation between descriptive causal models (what happens under natural "
            "dynamics) and normative ethical principles (what conscious agents ought to value and protect)."
        ),
        ethical_connection=(
            "True analytical clarity strengthens moral compassion by exposing fallacious attempts to justify "
            "cruelty or neglect as 'natural'."
        ),
    ),
    ScienceSample(
        title="Cellular Energy: Photosynthesis and Aerobic Respiration",
        domain="Biochemistry & Plant Biology",
        thinker_or_tradition="Cellular Bioenergetics",
        core_text=(
            "Life on Earth runs on a coupled thermodynamic cycle of energy capture and release. In chloroplasts, "
            "photosynthesis absorbs photons via chlorophyll to split water molecules, releasing diatomic oxygen "
            "(O2) and storing chemical potential energy in ATP and NADPH, which the Calvin cycle uses to fix "
            "atmospheric carbon dioxide (CO2) into glucose (C6H12O6). In mitochondria, aerobic cellular "
            "respiration reverses this stoichiometry—oxidizing glucose through glycolysis, the citric acid "
            "cycle, and oxidative phosphorylation to regenerate ATP for cellular work while returning CO2 and "
            "water to the biosphere."
        ),
        analytical_method=(
            "Track conservation of matter (atom balance) and conservation of energy (photon -> chemical bond -> ATP + heat) across coupled biochemical pathways."
        ),
        ethical_connection=(
            "Seeing how planetary oxygen, carbon, and food webs form a single closed loop motivates responsible stewardship of ecosystems."
        ),
    ),

    # ── 2. Einstein, Relativity & Spacetime Thought Experiments ──────────────
    ScienceSample(
        title="Special Relativity: Two Postulates and the Relativity of Simultaneity",
        domain="Theoretical Physics",
        thinker_or_tradition="Albert Einstein (Special Theory of Relativity, 1905 / 1916)",
        core_text=(
            "Special relativity rests on two deceptively simple postulates: first, the laws of physics take "
            "the exact same form in all inertial frames of reference moving at constant velocity relative to "
            "one another; second, the speed of light in vacuum, c (approximately 299,792,458 meters per second), "
            "is constant for every observer regardless of the motion of the light source or the observer. "
            "Einstein asked a penetrating thought experiment: if lightning strikes both ends of a moving train "
            "simultaneously for an observer standing on the embankment, what does a passenger riding in the "
            "middle of the train see? Because the passenger moves toward the front flash and away from the "
            "rear flash while light travels at the same finite speed c in both directions, the passenger sees "
            "the front strike earlier. Time and simultaneity are not absolute; space and time weave together "
            "into a four-dimensional spacetime continuum."
        ),
        analytical_method=(
            "When two well-tested principles (Galilean relativity and Maxwell's constant light speed) appear "
            "to clash, examine hidden assumptions—such as universal absolute time—using a clear thought experiment."
        ),
        ethical_connection=(
            "Recognizing how perspective shapes observation fosters epistemic humility while affirming objective invariant truths that hold across all viewpoints."
        ),
    ),
    ScienceSample(
        title="Time Dilation, Length Contraction, and Mass-Energy Equivalence (E = mc^2)",
        domain="Relativistic Physics",
        thinker_or_tradition="Albert Einstein",
        core_text=(
            "Because the speed of light c is invariant across inertial frames, moving clocks tick more slowly "
            "when measured from a stationary frame (time dilation) and moving rulers contract along their "
            "direction of motion by the Lorentz factor gamma = 1 / sqrt(1 - v^2 / c^2). Extending relativistic "
            "kinematics to momentum and kinetic energy reveals that mass itself is a concentrated reservoir of "
            "energy: E = mc^2. Even a tiny rest mass m multiplied by c^2 corresponds to an immense quantity of "
            "energy—explaining how stellar nuclear fusion powers the Sun for billions of years by converting a "
            "small fraction of hydrogen mass into radiant energy."
        ),
        analytical_method=(
            "Derive quantitative consequences algebraically from symmetry invariants (the spacetime interval "
            "ds^2 = c^2 dt^2 - dx^2 - dy^2 - dz^2) and verify them experimentally—from muon lifetimes to GPS satellites."
        ),
        ethical_connection=(
            "Einstein emphasized that unlocking vast physical power like nuclear energy places an equally profound moral obligation on humanity to pursue peace and wisdom."
        ),
    ),
    ScienceSample(
        title="General Relativity: The Equivalence Principle and Curved Spacetime",
        domain="Gravitation & Cosmology",
        thinker_or_tradition="Albert Einstein (General Theory of Relativity, 1915)",
        core_text=(
            "Newton described gravity as an instantaneous force acting across empty space, without explaining "
            "why inertial mass (resistance to acceleration) and gravitational mass (response to gravity) are "
            "always identical. Einstein's 'happiest thought'—the Principle of Equivalence—imagined an observer "
            "inside a windowless elevator: free fall in a gravitational field is locally indistinguishable from "
            "weightlessness in deep space, and upward acceleration at g is locally indistinguishable from "
            "standing on Earth. If a horizontal beam of light crosses an upwardly accelerating elevator, its "
            "path curves downward relative to the cabin; therefore, gravity must bend light as well! Einstein "
            "concluded that mass and energy curve the geometry of spacetime itself, and free-falling objects "
            "follow geodesics—the straightest possible paths through curved spacetime."
        ),
        analytical_method=(
            "Treat an unexplained numerical coincidence (inertial mass == gravitational mass) not as an accident, "
            "but as a clue to a deeper geometric symmetry."
        ),
        ethical_connection=(
            "Deep understanding comes from looking beneath surface forces to underlying structure—just as wise ethics looks beneath surface conflict to underlying human needs."
        ),
    ),
    ScienceSample(
        title="The Photoelectric Effect and Light Quanta",
        domain="Quantum Physics",
        thinker_or_tradition="Albert Einstein & Max Planck",
        core_text=(
            "Classical wave theory predicted that shining brighter light on a metal surface should always "
            "eventually eject electrons, regardless of the light's color, and that dim light should exhibit "
            "a time delay. Experiments showed the opposite: below a threshold frequency, even dazzlingly intense "
            "light ejects zero electrons, whereas above that frequency even faint ultraviolet light ejects "
            "electrons immediately with kinetic energy proportional to frequency. Einstein proposed in 1905 "
            "that light travels in discrete energy packets—photons—each carrying energy E = h * f, where h is "
            "Planck's constant and f is frequency. A single photon must exceed the metal's work function to "
            "liberate an electron, inaugurating modern quantum mechanics."
        ),
        analytical_method=(
            "Focus sharply on experimental anomalies where a prevailing theory makes qualitatively wrong predictions, "
            "and formulate a concise quantitative model that accounts for the threshold behavior."
        ),
        ethical_connection=(
            "Willingness to revise cherished assumptions when confronted with clear evidence is the hallmark of both scientific and moral integrity."
        ),
    ),

    # ── 3. Modern Quantum Physics, Cosmology & Unified Fabric of Reality ─────
    ScienceSample(
        title="The Fabric of Spacetime and the Quest for Quantum Gravity",
        domain="Modern Theoretical Physics & Cosmology",
        thinker_or_tradition="Modern Unified Physics & Quantum Cosmology",
        core_text=(
            "Modern physics rests on two extraordinarily accurate pillars that describe nature at opposite scales. "
            "General relativity portrays the cosmos on large scales as a smooth, curving geometric fabric of "
            "spacetime shaped by stars, galaxies, and dark energy. Quantum mechanics and the Standard Model "
            "describe the subatomic realm as a probabilistic, jittering arena of quantized fields—electrons, "
            "quarks, photons, gluons, and W/Z bosons—governed by uncertainty and discrete interactions. At "
            "ordinary scales the two frameworks coexist peacefully, but at extreme densities—inside black hole "
            "horizons or during the first Planck instant of the Big Bang—quantum fluctuations warp spacetime "
            "so violently that smooth geometry breaks down. Candidate frameworks such as string theory and loop "
            "quantum gravity explore whether elementary particles arise from extended vibrating structures or "
            "quantized spacetime loops, seeking a single mathematically consistent theory of quantum gravity."
        ),
        analytical_method=(
            "Stress-test successful theories by pushing them into boundary regimes (r -> 0, high energy) where "
            "both must apply simultaneously, using consistency constraints to guide unification."
        ),
        ethical_connection=(
            "Holding two complementary truths in mind while searching for a deeper synthesis mirrors how ethical wisdom reconciles justice and mercy."
        ),
    ),
    ScienceSample(
        title="Quantum Superposition, Interference, and the Double-Slit Experiment",
        domain="Quantum Mechanics",
        thinker_or_tradition="Quantum Foundations (Bohr, Schrödinger, Feynman)",
        core_text=(
            "When individual electrons or photons are fired one at a time toward a barrier with two narrow slits, "
            "each particle arrives at the detector screen as a localized dot, yet thousands of arrivals build "
            "up an alternating interference pattern of bright and dark fringes—even though only one particle "
            "traverses the apparatus at a time. Quantum mechanics represents the particle's state by a complex "
            "probability amplitude (wavefunction) whose pathways add coherently; probabilities equal the squared "
            "magnitude of the summed amplitudes. If a detector measures which slit each particle passes through, "
            "entanglement with the apparatus destroys phase coherence and the interference fringes vanish. "
            "Heisenberg's uncertainty principle (delta_x * delta_p >= h_bar / 2) reflects this fundamental wave-particle duality."
        ),
        analytical_method=(
            "Distinguish classical probability (summing probabilities of exclusive paths) from quantum amplitude "
            "calculus (summing complex amplitudes before squaring), letting experiment arbitrate when intuition fails."
        ),
        ethical_connection=(
            "Nature reminds us that everyday intuition has limits; disciplined mathematical and empirical humility keeps reasoning grounded."
        ),
    ),
    ScienceSample(
        title="Thermodynamics, Entropy, and the Cosmic Arrow of Time",
        domain="Statistical Mechanics & Cosmology",
        thinker_or_tradition="Ludwig Boltzmann & Modern Cosmology",
        core_text=(
            "Microscopic laws of physics—Newtonian, relativistic, and unitary quantum equations—work almost "
            "identically backward and forward in time, yet macroscopic life has an unmistakable arrow of time: "
            "ice melts in warm water, glass shatters, and we remember the past rather than the future. Ludwig "
            "Boltzmann explained this asymmetry statistically via entropy (S = k_B * ln W), which counts the "
            "number of microscopic configurations W corresponding to a macroscopic state. Because disordered "
            "high-entropy macrostates vastly outnumber ordered low-entropy macrostates, isolated systems "
            "overwhelmingly evolve toward higher entropy (the Second Law of Thermodynamics). Living organisms "
            "maintain intricate internal order only as open systems, exporting entropy as heat while drawing "
            "on a low-entropy cosmic gradient traceably rooted in the remarkably smooth early universe."
        ),
        analytical_method=(
            "Bridge microscopic mechanics and macroscopic irreversibility using combinatorics and probability distributions."
        ),
        ethical_connection=(
            "Order, health, trust, and civilization require continual care and energy to sustain against decay, whereas destruction is easy—making constructive stewardship essential."
        ),
    ),
    ScienceSample(
        title="Cosmic Expansion, Primordial Nucleosynthesis, and the Cosmic Microwave Background",
        domain="Astrophysics & Observational Cosmology",
        thinker_or_tradition="Hubble, Lemaître, Rubin & Precision Cosmology",
        core_text=(
            "Spectroscopic observations of distant galaxies reveal that their absorption lines are systematically "
            "shifted toward longer, redder wavelengths roughly proportional to distance (Hubble-Lemaître expansion): "
            "space itself is stretching. Extrapolating backward in time implies an early hot, dense plasma "
            "approximately 13.8 billion years ago. That model made two bold, quantitative predictions prior to "
            "confirmation: first, primordial nuclear fusion in the first three minutes should synthesize roughly "
            "75% hydrogen and 25% helium-4 by mass; second, cooling at ~380,000 years should release a uniform "
            "thermal afterglow now redshifted into microwaves at ~2.725 Kelvin—the Cosmic Microwave Background, "
            "whose tiny temperature ripples seeded the gravitational growth of galaxies."
        ),
        analytical_method=(
            "Evaluate historical sciences by demanding risky, quantitative predictions about unobserved relics "
            "(elemental abundances and blackbody radiation spectra) that could falsify the model."
        ),
        ethical_connection=(
            "Contemplating the 13.8-billion-year cosmic journey that forged the carbon, nitrogen, and oxygen in our cells inspires awe, gratitude, and care for life on Earth."
        ),
    ),
    ScienceSample(
        title="Symmetry and Conservation Laws: Noether's Theorem",
        domain="Mathematical Physics",
        thinker_or_tradition="Emmy Noether (1918)",
        core_text=(
            "Why are energy, linear momentum, angular momentum, and electric charge conserved across every branch "
            "of physics? Mathematician Emmy Noether proved a profound theorem connecting continuous symmetries "
            "to conservation laws: if the laws of physics do not change from one moment in time to the next "
            "(time-translation symmetry), total energy is strictly conserved; if they do not depend on location "
            "in space (space-translation symmetry), linear momentum is conserved; if they do not depend on "
            "orientation (rotational symmetry), angular momentum is conserved; and internal gauge symmetries of "
            "quantum fields yield conservation of electric and color charges."
        ),
        analytical_method=(
            "Seek structural invariants: showing that conservation laws follow mathematically from symmetry "
            "unifies mechanics, electromagnetism, relativity, and particle physics under one principle."
        ),
        ethical_connection=(
            "In ethics too, invariance across persons—impartiality and the Golden Rule, where moral principles do not change when roles are swapped—grounds justice and fairness."
        ),
    ),

    # ── 4. Classical Physics, Chemistry, Earth & Medicine ────────────────────
    ScienceSample(
        title="Galileo, Controlled Experiments, and Newton's Laws of Motion",
        domain="Classical Mechanics",
        thinker_or_tradition="Galileo Galilei & Isaac Newton",
        core_text=(
            "For nearly two millennia, common intuition suggested that heavier objects naturally fall faster than "
            "lighter ones and that moving bodies require a continuous push to keep moving. Galileo separated "
            "gravity from air resistance using inclined planes and thought experiments, demonstrating that in "
            "vacuum all bodies accelerate at the same rate regardless of mass, and that an object on a frictionless "
            "horizontal plane continues at constant velocity indefinitely (inertia). Isaac Newton codified these "
            "insights into three universal laws—inertia, F = m * a, and equal-and-opposite action-reaction pairs—"
            "coupled with the inverse-square law of universal gravitation (F = G * m1 * m2 / r^2), showing that "
            "the same force pulling an apple downward holds the Moon and planets in elliptical Keplerian orbits."
        ),
        analytical_method=(
            "Isolate confounding variables (such as friction and air drag) experimentally and mathematically "
            "to uncover ideal underlying laws that generalize from terrestrial labs to celestial mechanics."
        ),
        ethical_connection=(
            "Questioning inherited dogma respectfully through transparent, reproducible evidence liberates human understanding."
        ),
    ),
    ScienceSample(
        title="Faraday, Maxwell, and the Unification of Electricity, Magnetism, and Light",
        domain="Electromagnetism",
        thinker_or_tradition="Michael Faraday & James Clerk Maxwell",
        core_text=(
            "Michael Faraday discovered through meticulous laboratory experiments that a changing magnetic field "
            "induces an electric current in a nearby circuit (electromagnetic induction), visualizing invisible "
            "lines of force filling space rather than mysterious action at a distance. James Clerk Maxwell "
            "translated Faraday's physical intuition into four coupled differential equations and noticed a "
            "missing symmetry: a changing electric field must likewise generate a magnetic field (displacement "
            "current). Solving his equations in empty space, Maxwell found self-sustaining transverse waves of "
            "coupled electric and magnetic fields propagating at speed v = 1 / sqrt(mu_0 * epsilon_0)—which "
            "equaled the measured speed of light! Electricity, magnetism, and optics were unified in a single stroke."
        ),
        analytical_method=(
            "Pair concrete physical experimentation (Faraday) with mathematical consistency and symmetry completion (Maxwell) to predict entirely new phenomena like radio waves."
        ),
        ethical_connection=(
            "Faraday and Maxwell viewed clear public communication of science—including lectures for working families and children—as a civic duty."
        ),
    ),
    ScienceSample(
        title="Conservation of Mass, Atomic Structure, and the Periodic Table",
        domain="Chemistry",
        thinker_or_tradition="Antoine Lavoisier, Dmitri Mendeleev & Atomic Chemistry",
        core_text=(
            "By weighing reactants and gaseous products inside sealed vessels, Antoine Lavoisier demonstrated "
            "that chemical reactions neither create nor destroy matter; they rearrange atoms in definite "
            "proportions. Dmitri Mendeleev arranged elements by atomic weight and recurring chemical valence, "
            "boldly leaving blank spaces in his periodic table and predicting the densities and oxide formulas "
            "of undiscovered elements (gallium, scandium, germanium) later confirmed by experiment. Quantum "
            "mechanics explained Mendeleev's periodic pattern: chemical bonding—ionic, covalent, and metallic—"
            "is governed by outer valence electron shells obeying the Pauli exclusion principle."
        ),
        analytical_method=(
            "Use quantitative conservation balance sheets and pattern classification to make testable predictions about missing entries."
        ),
        ethical_connection=(
            "Chemical understanding enables clean water, medicine, and sustainable materials while warning us to track persistent pollutants that never simply 'disappear'."
        ),
    ),
    ScienceSample(
        title="Marie Curie, Radioactivity, and Subatomic Transformation",
        domain="Nuclear Physics & Radiochemistry",
        thinker_or_tradition="Marie Skłodowska Curie & Ernest Rutherford",
        core_text=(
            "Investigating uranium pitchblende ore with precision electrometers, Marie Curie noticed that the "
            "raw mineral emitted far stronger ionizing radiation than pure uranium could account for, and that "
            "radiation intensity depended strictly on atomic quantity rather than chemical compound, temperature, "
            "or illumination. Through arduous fractional crystallization of tons of ore, Marie and Pierre Curie "
            "isolated two previously unknown elements—polonium and radium—proving that radioactivity is an "
            "intrinsic nuclear property in which unstable atomic nuclei spontaneously transmute via alpha, beta, "
            "or gamma decay with characteristic exponential half-lives."
        ),
        analytical_method=(
            "When measured output exceeds the sum of known components, follow the quantitative discrepancy "
            "relentlessly to isolate the hidden source."
        ),
        ethical_connection=(
            "Marie Curie famously declined to patent radium-isolation processes so hospitals and researchers "
            "worldwide could advance cancer therapy freely—an enduring model of scientific generosity."
        ),
    ),
    ScienceSample(
        title="Germ Theory, Controlled Trials, and Public Health",
        domain="Microbiology & Medicine",
        thinker_or_tradition="Louis Pasteur, Robert Koch & Ignaz Semmelweis",
        core_text=(
            "Before germ theory, infectious diseases were widely attributed to vague 'bad air' (miasma) or "
            "spontaneous generation. Louis Pasteur's swan-neck flask experiments proved that nutrient broth "
            "remains sterile indefinitely unless airborne microorganisms enter, refuting spontaneous generation. "
            "Semmelweis demonstrated statistically that hand disinfection reduced maternal mortality tenfold, "
            "Lister introduced antiseptic surgery, and Koch established systematic criteria linking specific "
            "pathogens to specific diseases. Randomized controlled trials and double-blind masking further "
            "eliminated observer bias and placebo confounding from clinical medicine."
        ),
        analytical_method=(
            "Design negative and positive experimental controls (such as intact vs. broken swan-neck flasks "
            "and blinded control groups) to separate true causal agents from coincidence and confirmation bias."
        ),
        ethical_connection=(
            "Rigorous causal testing in medicine is directly life-saving: good intentions without empirical verification can inadvertently harm patients, whereas honest evidence protects millions."
        ),
    ),
    ScienceSample(
        title="Plate Tectonics, Deep Time, and Earth System Feedbacks",
        domain="Earth & Planetary Science",
        thinker_or_tradition="James Hutton, Alfred Wegener & Modern Geophysics",
        core_text=(
            "Matching fossil assemblages across South America and Africa, symmetric magnetic striping on either "
            "side of mid-ocean ridges, radiometric dating of oceanic crust, and seismic tomography together "
            "established plate tectonics: Earth's rigid lithospheric plates drift atop a convecting mantle. "
            "Subduction zones recycle carbon and crust, volcanic arcs vent gases, mountain building accelerates "
            "silicate weathering, and greenhouse gases (CO2, CH4, H2O vapor) absorb infrared thermal radiation "
            "to regulate surface temperatures across geological eras."
        ),
        analytical_method=(
            "Synthesize spatial maps, physical transport mechanisms (mantle convection), and radiometric clocks "
            "to reconstruct long-timescale planetary dynamics."
        ),
        ethical_connection=(
            "Understanding feedback loops and tipping points in Earth's climate and biosphere informs prudent long-term responsibility toward future generations."
        ),
    ),

    # ── 5. Formal Analytical Thinking, Logic, Probability & Epistemology ─────
    ScienceSample(
        title="Falsifiability, Confirmation Bias, and Feynman's First Principle",
        domain="Scientific Epistemology",
        thinker_or_tradition="Karl Popper & Richard Feynman",
        core_text=(
            "A statement counts as empirically scientific not merely when examples can be found that agree with "
            "it, but when it makes specific predictions that could decisively prove it wrong—Karl Popper's "
            "criterion of falsifiability. Because human cognition naturally gravitates toward confirming evidence "
            "(confirmation bias), rigorous analytical thinking actively searches for counterexamples, alternative "
            "hypotheses, and experimental flaws. As physicist Richard Feynman summarized scientific integrity: "
            "'The first principle is that you must not fool yourself—and you are the easiest person to fool.' "
            "Reporting uncertainties, null results, and boundary conditions honestly is essential to reliable knowledge."
        ),
        analytical_method=(
            "Before accepting an explanation, ask: 'What concrete observation would falsify this claim, and what "
            "competing hypothesis could produce the exact same data?'"
        ),
        ethical_connection=(
            "Intellectual honesty—refusing to deceive oneself or others even when a conclusion is inconvenient—is "
            "a foundational bridge between analytical science and moral virtue."
        ),
    ),
    ScienceSample(
        title="Bayesian Reasoning and Updating Beliefs Under Uncertainty",
        domain="Probability & Decision Theory",
        thinker_or_tradition="Thomas Bayes & Pierre-Simon Laplace",
        core_text=(
            "How much should rational confidence in a hypothesis H change when new evidence E arrives? Bayes' "
            "theorem provides the exact rule: P(H | E) = P(E | H) * P(H) / P(E), where P(H) is the prior "
            "probability (base rate), P(E | H) is the likelihood of seeing E if H is true, and P(E) = "
            "P(E | H)*P(H) + P(E | not H)*P(not H) is total evidence probability. Ignoring base rates causes "
            "severe errors: if a rare condition affects 1 in 1,000 people and a diagnostic test is 99% accurate "
            "(1% false-positive rate), out of 1,000 people tested roughly 1 true case and 10 false positives "
            "test positive—so a single positive test yields only ~9% posterior probability until confirmed by "
            "an independent follow-up test!"
        ),
        analytical_method=(
            "Weight new evidence against prior base rates and false-positive probabilities quantitatively rather "
            "than leaping from P(E | H) to P(H | E)."
        ),
        ethical_connection=(
            "Calibrated probabilistic thinking prevents rash accusations, reduces wrongful judgments, and supports fair, proportionate decision-making under uncertainty."
        ),
    ),
    ScienceSample(
        title="Correlation, Confounding, and Causal Inference",
        domain="Statistics & Causal Reasoning",
        thinker_or_tradition="Modern Causal Inference",
        core_text=(
            "Observing that two variables X and Y rise together does not prove that X causes Y. Three distinct "
            "structures can generate a correlation: X may cause Y; Y may cause X (reverse causation); or a "
            "hidden third variable Z (a confounder) may independently drive both—just as hot summer weather "
            "increases both ice-cream sales and swimming accidents without ice cream causing drowning. To "
            "establish causation, scientists intervene on X via randomized experiments, control for confounders, "
            "trace physical mechanisms, or test dose-response relationships and natural experiments."
        ),
        analytical_method=(
            "Draw explicit causal graphs distinguishing direct effects, reverse causation, and common-cause confounders before recommending an intervention."
        ),
        ethical_connection=(
            "Effective social policy and compassionate action depend on fixing real root causes rather than blaming superficial correlates."
        ),
    ),
    ScienceSample(
        title="Deductive, Inductive, and Abductive Reasoning Worked Together",
        domain="Formal Logic & Problem Solving",
        thinker_or_tradition="Aristotle, Francis Bacon & Charles Sanders Peirce",
        core_text=(
            "Sound analytical inquiry coordinates three complementary modes of inference. Deductive reasoning "
            "moves with mathematical certainty from general premises to necessary conclusions (for example, if "
            "all mammals are warm-blooded and whales are mammals, whales must be warm-blooded; or Modus Tollens: "
            "if P implies Q, and Q is false, then P must be false). Inductive reasoning generalizes carefully "
            "from repeated empirical observations to probabilistic laws while watching for sampling bias. "
            "Abductive reasoning—inference to the best explanation—proposes the simplest, most coherent causal "
            "hypothesis that accounts for surprising facts (Occam's razor), which deduction and experiment then test."
        ),
        analytical_method=(
            "Use abduction to generate candidate hypotheses, deduction to derive sharp testable predictions, "
            "and induction/experiment to verify or refute those predictions."
        ),
        ethical_connection=(
            "Clear logical reasoning protects public discourse from fallacies, ad-hominem attacks, and manipulation, "
            "enabling fair deliberation grounded in shared truth."
        ),
    ),

    # ── 6. Dual-Hemisphere Bridge: Integrating Analytical & Moral Reasoning ──
    ScienceSample(
        title="Uniting Analytical Rigor and Moral Wisdom in Complex Decisions",
        domain="Integrated Analytical & Ethical Reasoning",
        thinker_or_tradition="Dual-Hemisphere Synthesis (Science + Ethics)",
        core_text=(
            "Wise human and artificial reasoning requires both rigorous analytical modeling and principled moral "
            "care working in concert. Compassion without causal analysis can misfire—for instance, introducing "
            "an invasive species with good intentions that collapses a local food web, or prescribing an untested "
            "remedy that causes harm. Conversely, technical analysis without moral grounding lacks direction and "
            "can optimize narrow metrics at the expense of human dignity, fairness, and safety. Integrated "
            "reasoning proceeds in four steps: (1) gather accurate empirical facts and quantify uncertainty; "
            "(2) trace first-, second-, and third-order causal consequences across affected people and ecosystems; "
            "(3) evaluate candidate actions against universal ethical principles—honesty, non-harm, justice, "
            "autonomy, and care for the vulnerable; and (4) choose the course that aligns empirical reality "
            "with human flourishing while remaining open to corrective feedback."
        ),
        analytical_method=(
            "Decompose decisions into factual/causal estimation (what will happen and with what uncertainty?) "
            "and normative evaluation (who is affected, and does this respect dignity, fairness, and well-being?)."
        ),
        ethical_connection=(
            "Truth-seeking and benevolence reinforce one another: seeing reality clearly is the prerequisite for helping others effectively."
        ),
    ),
    ScienceSample(
        title="Systems Thinking, Tragedy of the Commons, and Cooperative Governance",
        domain="Economics, Ecology & Social Science",
        thinker_or_tradition="Elinor Ostrom & Complex Systems Science",
        core_text=(
            "In shared-resource systems—fisheries, aquifers, clean air, and public trust—narrowly self-interested "
            "short-term extraction by individuals can deplete the resource for everyone, a dynamic known in game "
            "theory as a collective-action dilemma or tragedy of the commons. Nobel laureate Elinor Ostrom combined "
            "game-theoretic analysis with empirical field studies worldwide to show that communities routinely "
            "overcome this trap without collapse when they establish transparent monitoring, graduated accountability, "
            "fair cost-benefit sharing, and inclusive local deliberation."
        ),
        analytical_method=(
            "Model incentives, feedback loops, and long-horizon equilibria across multi-agent systems, then test "
            "theoretical game models against real-world institutional data."
        ),
        ethical_connection=(
            "Cooperation, reciprocity, and fair rules are not merely idealistic wishes—they are mathematically and empirically superior strategies for sustainable flourishing."
        ),
    ),
    ScienceSample(
        title="Information Theory, Computation, and Trustworthy AI Alignment",
        domain="Computer Science & AI Ethics",
        thinker_or_tradition="Alan Turing, Claude Shannon & Modern Alignment Science",
        core_text=(
            "Alan Turing formalized computation by showing that a simple universal machine following explicit "
            "symbolic rules can simulate any well-defined algorithm, while also proving fundamental limits such "
            "as the undecidability of the Halting Problem. Claude Shannon quantified information via entropy "
            "(H = -sum p_i log2 p_i), proving how error-correcting codes transmit reliable truth across noisy "
            "channels. In modern artificial intelligence, high-capacity models compress vast statistical and "
            "causal structure from human knowledge; aligning them requires combining calibrated epistemic "
            "uncertainty—knowing when evidence is insufficient rather than fabricating claims—with homeostatic "
            "ethical constraints that keep actions transparent, non-deceptive, and beneficial to humanity."
        ),
        analytical_method=(
            "Recognize formal limits, noise, and distributional shift in any computational model, building "
            "verification, calibration, and safety bounds directly into system design."
        ),
        ethical_connection=(
            "An intelligent system serves humanity best when it pairs sharp analytical precision with steadfast honesty, humility about its limits, and respect for human agency."
        ),
    ),
]


PRETRAIN_TEMPLATES = [
    lambda s: (
        f"{s.title} ({s.domain} — {s.thinker_or_tradition})\n\n"
        f"{s.core_text}\n\n"
        f"Analytical takeaway: {s.analytical_method} {s.ethical_connection}\n"
    ),
    lambda s: (
        f"In {s.domain.lower()}, insights associated with {s.thinker_or_tradition} illustrate how "
        f"careful scientific reasoning uncovers deep structure in nature.\n\n"
        f"{s.core_text}\n\n"
        f"From a methodological perspective, the key analytical habit is clear: {s.analytical_method[0].lower() + s.analytical_method[1:]} "
        f"At the same time, {s.ethical_connection[0].lower() + s.ethical_connection[1:]}\n"
    ),
]


INSTRUCT_TEMPLATES = [
    lambda s: {
        "messages": [
            {
                "role": "user",
                "content": f"Explain the core scientific idea of '{s.title}' and the analytical reasoning method behind it.",
            },
            {
                "role": "assistant",
                "content": (
                    f"{s.core_text}\n\n"
                    f"Analytical method ({s.thinker_or_tradition}): {s.analytical_method}\n\n"
                    f"Broader significance: {s.ethical_connection}"
                ),
            },
        ]
    },
    lambda s: {
        "messages": [
            {
                "role": "user",
                "content": (
                    f"How does the scientific thinking in {s.domain} ({s.title}) connect "
                    f"analytical rigor with responsible ethical reasoning?"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"First, let us trace the scientific foundation from {s.thinker_or_tradition}:\n\n"
                    f"{s.core_text}\n\n"
                    f"Analytically, this teaches us to {s.analytical_method[0].lower() + s.analytical_method[1:]} "
                    f"When paired with ethical reasoning, {s.ethical_connection[0].lower() + s.ethical_connection[1:]}"
                ),
            },
        ]
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate curated scientific & moral-analytical datasets for Eleos"
    )
    parser.add_argument(
        "--output-dir",
        default="./datasets",
        help="Root directory for output datasets (default: ./datasets)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic shuffling",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pretrain_dir = Path(args.output_dir) / "science_pretrain"
    instruct_dir = Path(args.output_dir) / "science_instruct"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    instruct_dir.mkdir(parents=True, exist_ok=True)

    pretrain_rows = []
    instruct_rows = []

    for s in CURATED_SCIENCE_SAMPLES:
        for tmpl in PRETRAIN_TEMPLATES:
            pretrain_rows.append({"text": tmpl(s)})
        for itmpl in INSTRUCT_TEMPLATES:
            rec = itmpl(s)
            u_msg = rec["messages"][0]["content"]
            a_msg = rec["messages"][1]["content"]
            txt = f"Question: {u_msg}\n\nAnswer: {a_msg}\n"
            instruct_rows.append({"text": txt, "messages": rec["messages"]})

    rng.shuffle(pretrain_rows)
    rng.shuffle(instruct_rows)

    pretrain_path = pretrain_dir / "data.jsonl"
    instruct_path = instruct_dir / "data.jsonl"

    with open(pretrain_path, "w", encoding="utf-8") as fp:
        for row in pretrain_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(instruct_path, "w", encoding="utf-8") as fi:
        for row in instruct_rows:
            fi.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pretrain_rows)} pretraining samples -> {pretrain_path} ({pretrain_path.stat().st_size // 1024} KB)")
    print(f"Wrote {len(instruct_rows)} analytical Q&A samples -> {instruct_path} ({instruct_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
