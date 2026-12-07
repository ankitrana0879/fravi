export interface SimpleVibeOption {
  id: string;
  emoji: string;
  label: string;
  cardTitle: string;
  resultHeadline: string;
  sectionKey: string;
  sectionTabLabel: string;
  emptyStateMessage: string;
  poses: string[];
  expressions: string[];
  jawlineEnabled: boolean;
  minJawlineScore: number;
  customText: string;
}

export const SIMPLE_VIBE_OPTIONS: SimpleVibeOption[] = [
  {
    id: "best",
    emoji: "✨",
    label: "Best of everything",
    cardTitle: "Best of everything",
    resultHeadline: "ur best shots from every angle",
    sectionKey: "top_picks",
    sectionTabLabel: "Top picks",
    emptyStateMessage: "showing the highest-quality moments from ur clip.",
    poses: [],
    expressions: [],
    jawlineEnabled: false,
    minJawlineScore: 0,
    customText: "",
  },
  {
    id: "looking_good",
    emoji: "😎",
    label: "Looking good",
    cardTitle: "Looking good",
    resultHeadline: "ur cleanest, best-lit looks",
    sectionKey: "vibe_match",
    sectionTabLabel: "Looking good",
    emptyStateMessage: "showing ur sharpest camera-facing & well-lit moments.",
    poses: ["looking_at_camera", "three_quarter", "head_tilt"],
    expressions: ["smiling", "soft smile", "smirk"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    customText: "",
  },
  {
    id: "gym_pics",
    emoji: "💪",
    label: "Gym pics",
    cardTitle: "Gym pics",
    resultHeadline: "ur hardest gym & fit checks",
    sectionKey: "gym_fit",
    sectionTabLabel: "Gym pics",
    emptyStateMessage: "showing ur strongest upper-body & fit-check angles.",
    poses: [
      "flexed_arms",
      "biceps_flexed",
      "arm_definition",
      "v_taper",
      "front_double_biceps",
      "gym_mirror_flex",
    ],
    expressions: [],
    jawlineEnabled: false,
    minJawlineScore: 0,
    customText: "make my arms look defined",
  },
  {
    id: "aesthetic",
    emoji: "🌸",
    label: "Aesthetic",
    cardTitle: "Aesthetic",
    resultHeadline: "ur most aesthetic frames",
    sectionKey: "vibe_match",
    sectionTabLabel: "Aesthetic",
    emptyStateMessage: "showing ur softest lighting & aesthetic compositions.",
    poses: ["head_tilt", "looking_away", "over_the_shoulder"],
    expressions: ["soft smile", "smiling"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    customText: "soft girl aesthetic",
  },
  {
    id: "candid",
    emoji: "📸",
    label: "Candid",
    cardTitle: "Candid",
    resultHeadline: "ur best candid moments",
    sectionKey: "candid_gold",
    sectionTabLabel: "Candid",
    emptyStateMessage: "showing ur most natural, off-guard & relaxed frames.",
    poses: ["looking_away", "over_the_shoulder", "walking"],
    expressions: ["laughing", "smiling", "candid/off-guard"],
    jawlineEnabled: false,
    minJawlineScore: 0,
    customText: "",
  },
  {
    id: "jawline",
    emoji: "😮‍💨",
    label: "Jawline",
    cardTitle: "Jawline",
    resultHeadline: "ur sharpest jawline angles",
    sectionKey: "jawline_hits",
    sectionTabLabel: "Jawline",
    emptyStateMessage:
      "showing ur sharpest side-profile & three-quarter jaw angles.",
    poses: ["side_profile", "three_quarter"],
    expressions: [],
    jawlineEnabled: true,
    minJawlineScore: 55,
    customText: "",
  },
];

export const SECTION_LABELS_BY_KEY: Record<string, string> = {
  top_picks: "Top picks",
  jawline_hits: "Jawline",
  gym_fit: "Gym pics",
  candid_gold: "Candid",
  vibe_match: "Matches ur vibe",
};

export function getVibeCopy(vibeId?: string | null): SimpleVibeOption {
  const found = SIMPLE_VIBE_OPTIONS.find((v) => v.id === vibeId);
  return found ?? SIMPLE_VIBE_OPTIONS[0];
}
