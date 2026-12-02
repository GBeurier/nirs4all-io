export const state = {
  files: [],
  decoded: [],
  plan: null,
  tablePlan: null,
  spec: null,
  activeViz: "spectra",
  activeSignal: "",
  activeTarget: "",
  colorBy: "target",
  sampleLimit: 180,
  validation: null,
  specEditError: null,
  tableAssemblyError: null,
  auxiliaryAssembly: null,
  userVizSelected: false,
  // The one-shot view (mode === "oneshot") is the landing experience, unchanged;
  // the iterative builder (mode === "builder") is the prominent toggle.
  mode: "oneshot",
  confirmed: [],
  proposals: [],
  confirmedEchoes: [],
  steps: [],
  workingSpec: null,
  assembled: null,
  assembleError: null,
  builderError: null,
  // Input binding. `inputBusy` counts file-set changes in flight, from the moment a
  // change starts (before any byte is read) until its re-run has finished; decision
  // actions are refused meanwhile. `inputRevision` moves when a change starts and
  // when it is committed, so a re-run overtaken by a newer change can tell and stop
  // without publishing. `inputEpoch` moves on reset so a late read cannot restore files.
  inputBusy: 0,
  inputRevision: 0,
  inputEpoch: 0,
};
