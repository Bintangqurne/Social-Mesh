import { YouTubeRequestError } from "../youtube/types.js";
import type { YouTubeClient } from "../youtube/youtube.client.js";

export interface ApiRequestCounts {
  searchRequests: number;
  videoDetailRequests: number;
  channelRequests: number;
  liveChatRequests: number;
  otherRequests: number;
  total: number;
}

function emptyCounts(): ApiRequestCounts {
  return {
    searchRequests: 0,
    videoDetailRequests: 0,
    channelRequests: 0,
    liveChatRequests: 0,
    otherRequests: 0,
    total: 0,
  };
}

export class ContinuousApiBudget {
  private cycle = emptyCounts();
  private run = emptyCounts();
  private lastSuccessfulApiCall?: string;

  constructor(
    private readonly client: Pick<YouTubeClient, "get">,
    private readonly maximumPerCycle: number,
    private readonly maximumPerRun: number,
    private readonly now: () => Date = () => new Date(),
  ) {}

  startCycle(): void {
    this.cycle = emptyCounts();
  }

  async get<T>(resource: string, params: Record<string, string | number>): Promise<T> {
    if (this.cycle.total >= this.maximumPerCycle) {
      throw new YouTubeRequestError(
        "localBudgetExceeded",
        `Local per-cycle API request limit ${this.maximumPerCycle} reached.`,
      );
    }
    if (this.run.total >= this.maximumPerRun) {
      throw new YouTubeRequestError(
        "localBudgetExceeded",
        `Local per-run API request limit ${this.maximumPerRun} reached.`,
      );
    }
    this.increment(this.cycle, resource);
    this.increment(this.run, resource);
    const result = await this.client.get<T>(resource, params);
    this.lastSuccessfulApiCall = this.now().toISOString();
    return result;
  }

  cycleCounts(): ApiRequestCounts {
    return { ...this.cycle };
  }

  runCounts(): ApiRequestCounts {
    return { ...this.run };
  }

  lastSuccessfulAt(): string | undefined {
    return this.lastSuccessfulApiCall;
  }

  private increment(counts: ApiRequestCounts, resource: string): void {
    counts.total += 1;
    if (resource === "search") counts.searchRequests += 1;
    else if (resource === "videos") counts.videoDetailRequests += 1;
    else if (resource === "channels") counts.channelRequests += 1;
    else if (resource === "liveChat/messages") counts.liveChatRequests += 1;
    else counts.otherRequests += 1;
  }
}
