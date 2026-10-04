import {
  callsToAction,
  fictionalBrand,
  fictionalBrandNumbers,
  fictionalBrandWords,
  gamblingTerms,
  moneyValues,
  promotionClaims,
  qualityClaims,
  speedTrustClaims,
  transactionTerms,
} from "./vocabularies.js";
import type { SyntheticRandom } from "./mutations.js";
import { antiJudolTemplates, hardNegativeTemplates } from "./hard-negative.js";

export const syntheticLabels = ["JUDOL_PROMOTION", "JUDOL_DISCUSSION", "NON_JUDOL", "UNCERTAIN"] as const;
export type SyntheticLabel = (typeof syntheticLabels)[number];
export type SyntheticDifficulty = "EASY" | "MEDIUM" | "HARD";

export interface SyntheticTemplate {
  id: string;
  label: SyntheticLabel;
  difficulty: SyntheticDifficulty;
  concepts: string[];
  context?: string;
  ambiguousTerm?: string;
  render(random: SyntheticRandom): string;
}

function pick(random: SyntheticRandom, items: readonly string[]): string {
  return random.pick(items) ?? "";
}

function brand(random: SyntheticRandom): string {
  return fictionalBrand(pick(random, fictionalBrandWords), pick(random, fictionalBrandNumbers));
}

function destination(random: SyntheticRandom): string {
  return `${brand(random)}.example.invalid`;
}

const promotionTemplates: SyntheticTemplate[] = [
  { id: "promotion-term-quality-cta", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["gambling", "promotion", "cta"], render: (r) => `${pick(r, gamblingTerms)} ${pick(r, qualityClaims)} ${pick(r, callsToAction)}` },
  { id: "promotion-money-transaction-cta", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["money_claim", "transaction", "cta"], render: (r) => `modal ${pick(r, moneyValues)} bisa ${pick(r, transactionTerms)} ${pick(r, callsToAction)}` },
  { id: "promotion-claim-term-destination", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["promotion", "gambling", "destination"], render: (r) => `${pick(r, promotionClaims)} ${pick(r, gamblingTerms)} ${destination(r)}` },
  { id: "promotion-brand-quality-bonus", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["fictional_brand", "promotion", "gambling"], render: (r) => `${brand(r)} ${pick(r, qualityClaims)} ${pick(r, promotionClaims)}` },
  { id: "promotion-testimonial-cta", label: "JUDOL_PROMOTION", difficulty: "MEDIUM", concepts: ["testimonial", "money_claim", "cta"], render: (r) => `tadi modal ${pick(r, moneyValues)} sekarang cair ${pick(r, moneyValues)} ${pick(r, callsToAction)}` },
  { id: "promotion-transaction-speed-destination", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["transaction", "trust", "destination"], render: (r) => `${pick(r, transactionTerms)} ${pick(r, speedTrustClaims)} di ${destination(r)}` },
  { id: "promotion-slot-bonus-depo", label: "JUDOL_PROMOTION", difficulty: "EASY", concepts: ["gambling", "promotion", "transaction"], render: (r) => `${pick(r, gamblingTerms)} ${pick(r, promotionClaims)} depo ${pick(r, moneyValues)}` },
  { id: "promotion-brand-cta", label: "JUDOL_PROMOTION", difficulty: "MEDIUM", concepts: ["fictional_brand", "cta", "destination"], render: (r) => `${brand(r)} resmi ${pick(r, callsToAction)} ${destination(r)}` },
  { id: "promotion-trust-withdraw", label: "JUDOL_PROMOTION", difficulty: "MEDIUM", concepts: ["transaction", "trust", "gambling"], render: (r) => `${pick(r, speedTrustClaims)} buat pemain ${pick(r, gamblingTerms)} ${pick(r, callsToAction)}` },
  { id: "promotion-cashout-money", label: "JUDOL_PROMOTION", difficulty: "MEDIUM", concepts: ["transaction", "money_claim", "promotion"], render: (r) => `cashout ${pick(r, moneyValues)} tanpa ribet ${pick(r, promotionClaims)}` },
  { id: "promotion-hard-implied", label: "JUDOL_PROMOTION", difficulty: "HARD", concepts: ["money_claim", "transaction", "destination"], render: (r) => `receh doang tadi sekarang udah cair ${pick(r, moneyValues)}, ${destination(r)}` },
  { id: "promotion-hard-pattern", label: "JUDOL_PROMOTION", difficulty: "HARD", concepts: ["gambling", "testimonial", "cta"], render: (r) => `pola ${pick(r, qualityClaims)} bikin ${pick(r, gamblingTerms)} malam ini mantap, ${pick(r, callsToAction)}` },
];

const discussionTemplates: SyntheticTemplate[] = [
  ...antiJudolTemplates,
  { id: "discussion-block-site", label: "JUDOL_DISCUSSION", difficulty: "EASY", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: () => "semoga situs judi segera diblokir" },
  { id: "discussion-victims", label: "JUDOL_DISCUSSION", difficulty: "MEDIUM", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: (r) => `korban ${pick(r, ["judi online", "slot", "judol"])} makin banyak` },
  { id: "discussion-question", label: "JUDOL_DISCUSSION", difficulty: "MEDIUM", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: (r) => `kenapa iklan ${pick(r, ["judi online", "slot", "judol"])} sering muncul?` },
  { id: "discussion-warning", label: "JUDOL_DISCUSSION", difficulty: "EASY", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: (r) => `jangan main ${pick(r, ["judi online", "slot", "judol"])}, bikin kecanduan` },
];

const normalNegativeTemplates: SyntheticTemplate[] = [
  { id: "negative-sports", label: "NON_JUDOL", difficulty: "EASY", concepts: ["sports"], context: "sports", render: (r) => `${pick(r, ["mainnya", "golnya", "pertandingannya"])} bagus banget hari ini` },
  { id: "negative-tech-camera", label: "NON_JUDOL", difficulty: "EASY", concepts: ["technology"], context: "technology", render: () => "kamera yang dipakai apa? hasilnya jernih" },
  { id: "negative-tech-laptop", label: "NON_JUDOL", difficulty: "EASY", concepts: ["technology"], context: "technology", render: (r) => `laptop ini RAM-nya ${pick(r, ["berapa", "bisa ditambah", "cukup buat kerja"])}` },
  { id: "negative-education", label: "NON_JUDOL", difficulty: "EASY", concepts: ["education"], context: "education", render: () => "videonya informatif, jadi lebih paham materinya" },
  { id: "negative-music", label: "NON_JUDOL", difficulty: "EASY", concepts: ["music"], context: "music", render: () => "lagunya enak didengar sambil kerja" },
  { id: "negative-food", label: "NON_JUDOL", difficulty: "EASY", concepts: ["food"], context: "food", render: () => "resepnya simpel, nanti mau coba masak" },
  { id: "negative-travel", label: "NON_JUDOL", difficulty: "EASY", concepts: ["travel"], context: "travel", render: () => "pemandangannya bagus, jadi pengin liburan" },
  { id: "negative-conversation", label: "NON_JUDOL", difficulty: "EASY", concepts: ["conversation"], context: "conversation", render: (r) => `${pick(r, ["semangat terus", "makasih infonya", "hadir nyimak", "keren banget"]) } bang` },
  ...hardNegativeTemplates,
];

const uncertainTemplates: SyntheticTemplate[] = [
  { id: "uncertain-gacor", label: "UNCERTAIN", difficulty: "MEDIUM", concepts: ["ambiguous", "gacor"], ambiguousTerm: "gacor", render: () => "gacor nih malam ini" },
  { id: "uncertain-wd", label: "UNCERTAIN", difficulty: "MEDIUM", concepts: ["ambiguous", "wd"], ambiguousTerm: "wd", render: () => "mantap bisa wd" },
  { id: "uncertain-hoki", label: "UNCERTAIN", difficulty: "MEDIUM", concepts: ["ambiguous", "money"], render: () => "lagi hoki banget hari ini" },
  { id: "uncertain-scatter", label: "UNCERTAIN", difficulty: "HARD", concepts: ["ambiguous", "scatter"], ambiguousTerm: "scatter", render: () => "scatter terus dari tadi" },
  { id: "uncertain-cuan", label: "UNCERTAIN", difficulty: "MEDIUM", concepts: ["ambiguous", "money"], render: () => "cuan banget hari ini" },
  { id: "uncertain-pattern", label: "UNCERTAIN", difficulty: "HARD", concepts: ["ambiguous", "pattern"], render: () => "polanya lagi enak banget" },
];

export const templatesByLabel: Record<SyntheticLabel, SyntheticTemplate[]> = {
  JUDOL_PROMOTION: promotionTemplates,
  JUDOL_DISCUSSION: discussionTemplates,
  NON_JUDOL: normalNegativeTemplates,
  UNCERTAIN: uncertainTemplates,
};
