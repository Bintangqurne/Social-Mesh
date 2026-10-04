import type { SyntheticTemplate } from "./templates.js";
import type { SyntheticRandom } from "./mutations.js";

function pick(random: SyntheticRandom, values: readonly string[]): string {
  return random.pick(values) ?? "";
}

export const hardNegativeTemplates: SyntheticTemplate[] = [
  { id: "hardware-slot-ram", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "hardware"], context: "computer_hardware", ambiguousTerm: "slot", render: (r) => `slot RAM ${pick(r, ["laptop", "PC", "notebook"])} ini masih kosong ${pick(r, ["satu", "dua", "di bagian kanan", "buat upgrade"])}` },
  { id: "hardware-slot-ssd", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "hardware"], context: "computer_hardware", ambiguousTerm: "slot", render: (r) => `slot SSD ${pick(r, ["kedua", "M.2", "tambahan"])} di ${pick(r, ["laptop saya", "motherboard ini", "unit baru"])} belum terpakai` },
  { id: "hardware-slot-pcie", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "hardware"], context: "computer_hardware", ambiguousTerm: "slot", render: (r) => `slot PCIe ${pick(r, ["x16", "x8", "x4"])} ini cocok buat ${pick(r, ["kartu grafis", "capture card", "network card"])}` },
  { id: "hardware-sim-slot", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "hardware"], context: "computer_hardware", ambiguousTerm: "slot", render: (r) => `slot kartu SIM ${pick(r, ["ponsel ini", "tablet saya", "HP lama"])} ${pick(r, ["rusak", "longgar", "tidak terbaca"])}` },
  { id: "bird-gacor-murai", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "bird"], context: "bird", ambiguousTerm: "gacor", render: (r) => `burung ${pick(r, ["murai", "cucak ijo", "kacer"])} saya gacor ${pick(r, ["dari pagi", "setelah dimandikan", "di rumah", "banget hari ini"])}` },
  { id: "bird-gacor-kenari", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "bird"], context: "bird", ambiguousTerm: "gacor", render: (r) => `${pick(r, ["kenari", "lovebird", "pleci"])} tetangga gacor ${pick(r, ["banget hari ini", "pas lomba", "sejak subuh", "di kandang baru"])}` },
  { id: "gaming-jackpot", label: "NON_JUDOL", difficulty: "HARD", concepts: ["hard_negative", "gaming"], context: "gaming", ambiguousTerm: "jackpot", render: (r) => `jackpot di game ${pick(r, ["balap", "petualangan", "arcade"])} ini ${pick(r, ["susah banget didapat", "munculnya jarang", "cuma hadiah event"])}` },
  { id: "schedule-slot", label: "NON_JUDOL", difficulty: "MEDIUM", concepts: ["hard_negative", "schedule"], context: "schedule", ambiguousTerm: "slot", render: (r) => `slot jadwal jam ${pick(r, ["delapan", "sembilan", "sepuluh", "dua siang"])} sudah penuh` },
  { id: "parking-slot", label: "NON_JUDOL", difficulty: "MEDIUM", concepts: ["hard_negative", "parking"], context: "parking", ambiguousTerm: "slot", render: (r) => `slot parkir ${pick(r, ["depan kampus", "mal", "stasiun", "kantor"])} sudah penuh` },
  { id: "sports-win", label: "NON_JUDOL", difficulty: "MEDIUM", concepts: ["hard_negative", "sports"], context: "sports", ambiguousTerm: "win", render: (r) => `tim ${pick(r, ["kita", "favorit", "sekolah"])} butuh win di pertandingan ${pick(r, ["malam ini", "besok", "kandang", "terakhir"])}` },
];

export const antiJudolTemplates: SyntheticTemplate[] = [
  { id: "discussion-government", label: "JUDOL_DISCUSSION", difficulty: "EASY", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: () => "pemerintah harus memberantas judi online" },
  { id: "discussion-advertising", label: "JUDOL_DISCUSSION", difficulty: "EASY", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: () => "iklan judi online makin meresahkan" },
  { id: "discussion-children", label: "JUDOL_DISCUSSION", difficulty: "MEDIUM", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: () => "bahaya judi online untuk anak muda itu nyata" },
  { id: "discussion-addiction", label: "JUDOL_DISCUSSION", difficulty: "MEDIUM", concepts: ["discussion", "anti_judol"], context: "anti_judol", render: () => "orang bisa kecanduan judi karena promosi seperti ini" },
];
