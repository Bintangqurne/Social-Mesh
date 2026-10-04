export const gamblingTerms = [
  "slot",
  "judol",
  "judi online",
  "casino",
  "bet",
  "betting",
  "scatter",
  "maxwin",
  "jackpot",
  "gacor",
] as const;

export const transactionTerms = ["depo", "deposit", "wd", "withdraw", "topup", "cashout"] as const;
export const promotionClaims = [
  "bonus member baru",
  "bonus new member",
  "bonus deposit",
  "promo hari ini",
  "claim bonus",
  "bonus harian",
] as const;
export const callsToAction = [
  "daftar sekarang",
  "cek link",
  "link di bio",
  "klik link",
  "join sekarang",
  "langsung daftar",
] as const;
export const qualityClaims = ["gacor banget", "lagi panas", "pola lagi bagus", "peluangnya mantap"] as const;
export const moneyValues = ["10k", "20k", "25k", "50k", "100k", "20rb", "50rb", "100 ribu", "1jt", "2jt", "5 juta"] as const;
export const speedTrustClaims = ["wd cepat", "wd satset", "proses cepat", "admin amanah", "pasti bayar", "langsung cair"] as const;

const fictionalBrandWords = ["mega", "nova", "royal", "spin", "win", "luck", "star", "max"] as const;
const fictionalBrandNumbers = ["77", "88", "99", "123", "168"] as const;

export function fictionalBrand(word: string, number: string): string {
  return `${word}${number}`;
}

export { fictionalBrandNumbers, fictionalBrandWords };
