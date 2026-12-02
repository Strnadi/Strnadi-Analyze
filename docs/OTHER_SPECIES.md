# Other species: what the platform's model would have to do, and what exists to build on

Written 2026-12-02 as working notes, not as thesis text. **Every reference below is quoted from
memory and has to be checked against the source before it is cited anywhere**; none was opened
while writing this. No data of a second species is in the workspace, so nothing here is measured.

The question for each case is which parts of the Yellowhammer pipeline carry over:

- the **encoder recipe** (a small network trained from scratch on a few thousand labelled clips,
  weak labels as candidate sets, recording-grouped folds, the label audit by disagreement);
- the **factorised head** (is the animal there? is the vocalisation complete? which type?);
- the **element table** (classes written as ordered sequences of named elements) and the
  per-frame element tags;
- the **fixed map** of the embedding, and one level up the species atlas
  (`losses/species_atlas.py`: a place per species, inside it a place per class).

| Case | What the classes are | What carries over | What does not | Published work to start from (verify) |
|---|---|---|---|---|
| **Tree pipit, individuals** | individual males; each sings a repertoire of syllable types that is his own | element tags as "syllable types"; the embedding with one place per male; recording-grouped folds become male-grouped | the class list is open (new males every season): a classifier head is the wrong output, a verification embedding with a threshold is the right one | Petrusková et al. 2016, Methods in Ecology and Evolution: repertoire-based individual acoustic monitoring of the tree pipit; follow-ups of the same Prague group on return rates and territories |
| **Yellowhammer, individuals** | individual males; the initial phrase differs between males, the ending is the dialect | the same recordings; the phrase part of the element tags locates what to compare | tried once here and failed: `experiments/identity_embedding.py`, same-or-different-male error 32 %, bird count in mixtures almost never right. The training signal was ringed males across years (107 males): too few, and song types change between years | Hiett & Catchpole 1982 (song repertoires of the Yellowhammer); Caro et al. 2009 (individual and local signatures); the project's own ringed-male recordings |
| **Bats** | species (or sonotypes) by the shape of the echolocation call: frequency-modulated sweeps of a few ms | the encoder recipe with other settings: 192-384 kHz audio, windows of tens of ms; shape primitives (sweep down, constant tone) instead of named elements; detector-then-classifier, because calls are sparse | "complete / unfinished" has no meaning; calls of several animals overlap, so several labels per window | Mac Aodha et al. 2018, PLoS Computational Biology (Bat Detective; already in the thesis bibliography); the bat call classification paper already cited in the theory chapter |
| **Sperm whales** | coda types: patterns of 3-40 clicks told apart by RHYTHM (inter-click intervals) and tempo; clans share coda repertoires | the map (codas of a clan cluster), weak labels per recording, the audit by disagreement | the spectrogram encoder and the element table: a click has no pitch to speak of, the class is the timing. The input is the list of click times; the thesis already says the table does not fit rhythm-defined classes | Rendell & Whitehead 2003 (vocal clans); Gero et al. 2016 (coda dialects in the Caribbean); Sharma et al. 2024, Nature Communications (combinatorial structure of codas, Project CETI) |
| **Humpback whales** | units -> phrases -> themes -> song; the song of a population changes from year to year | the element tags (units), and the table one level up (a theme is an ordered sequence of units); the fixed map to follow a population's song drifting over the years | 4 s windows: a phrase lasts tens of seconds and a song many minutes, so the temporal module needs minutes of context or a second stage over the unit sequence; band 0.1-4 kHz | Payne & McVay 1971 (song structure); Garland et al. 2011 (songs spreading across the South Pacific); Allen et al. 2021 (CNN detector; already in the thesis bibliography) |
| **Frogs** | species by advertisement call: stereotyped pulse trains; many species and many individuals call at once | detector + classifier with several labels per window; weak labels per recording; the label audit | one label per window; pulse RATE is a class feature, so 40 ms frames are too coarse for some species (use 10 ms frames, the encoder supports it); chorus overlap needs a multi-label head | AnuraSet (Cañas et al. 2023, Scientific Data): Neotropical anurans in passive recordings with frame-level labels; the Kaggle / LifeCLEF frog sets |

What this says about the platform:

1. **Three output types, not one.** Closed classes (dialects, species): the factorised or a plain
   head. Open sets (individuals): an embedding with a verification threshold and enrolment of new
   individuals without retraining; the fixed-direction loss does not apply as it is, because the
   class list is not fixed. Sequences over long time (whale song): tags per frame plus a second
   stage over the tag sequence.
2. **Two input types.** A spectrogram for tonal and broadband calls; event times for click
   trains. The encoder has to be chosen per project, the heads and the map can be shared.
3. **The atlas** (`losses/species_atlas.py`) is the common ground: every project's clips get a
   place in the species plane and a place inside their species, whatever head produced the class.
4. The cheapest real test of all this is a public data set with frame-level labels (AnuraSet for
   frogs; a bat set with call-level labels), trained with the existing recipe unchanged except
   for the window, the band and the class list.
