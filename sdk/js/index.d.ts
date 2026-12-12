export type TimestampInput = number | Date | string | null | undefined;
export type PolicyProfile = "production_assistant" | "aml_benchmark";
export type SearchMode = "path_a" | "baseline";
export type CompileProfile =
  | "legacy"
  | "aml"
  | "companion"
  | "chat"
  | "life"
  | "personal"
  | "work"
  | "build"
  | "coding"
  | "writing";

export interface MrMemMessage {
  role: string;
  content: string;
  timestamp?: TimestampInput;
  speaker?: string;
}

export interface MrMemClientOptions {
  userId?: string | null;
  token?: string | null;
  tokenEnv?: string | null;
  adminToken?: string | null;
  adminTokenEnv?: string | null;
  timeoutMs?: number;
  exclusiveInstance?: boolean;
  policyProfile?: PolicyProfile;
  searchMode?: SearchMode;
  readProfile?: string | null;
  fetchImpl?: typeof fetch | null;
}

export class MrMemError extends Error {
  readonly statusCode: number | null;
  constructor(message: string, opts?: { statusCode?: number | null });
}

export class MrMemUnavailable extends MrMemError {}
export class MrMemAuthError extends MrMemError {}
export class MrMemValidationError extends MrMemError {}

export function normalizeTimestampMs(value: TimestampInput): number | undefined;

export class MrMemClient {
  readonly baseUrl: string;
  readonly userId: string | null;
  readonly policyProfile: PolicyProfile;
  readonly searchMode: SearchMode;
  readonly readProfile: string | null;

  constructor(baseUrl: string, options?: MrMemClientOptions);

  health(): Promise<Record<string, unknown>>;

  add(params: {
    messages: MrMemMessage[];
    sessionId: string;
    requestId?: string | null;
    userId?: string | null;
    compileProfile?: CompileProfile | null;
  }): Promise<Record<string, unknown>>;

  addTurn(
    userMessage: string,
    assistantMessage: string,
    opts?: {
      sessionId?: string;
      turnId?: string | null;
      occurredAt?: TimestampInput;
      userId?: string | null;
      compileProfile?: CompileProfile | null;
    },
  ): Promise<Record<string, unknown>>;

  search(
    query: string,
    opts?: {
      topK?: number;
      asOf?: Date | string | number | null;
      options?: string[] | null;
      filterEmptyMeta?: boolean;
      policyProfile?: PolicyProfile | null;
      searchMode?: SearchMode | null;
      readProfile?: string | null;
      userId?: string | null;
    },
  ): Promise<Record<string, unknown>>;

  searchClean(
    query: string,
    opts?: {
      topK?: number;
      asOf?: Date | string | number | null;
      options?: string[] | null;
      policyProfile?: PolicyProfile | null;
      searchMode?: SearchMode | null;
      readProfile?: string | null;
      userId?: string | null;
    },
  ): Promise<Record<string, unknown>>;

  discover(
    query: string,
    opts?: {
      topK?: number;
      asOf?: Date | string | number | null;
      userId?: string | null;
    },
  ): Promise<Record<string, unknown>>;

  purge(opts?: {
    sessionId?: string | null;
    recordIds?: string[] | null;
    userId?: string | null;
  }): Promise<Record<string, unknown>>;

  flush(opts?: { userId?: string | null }): Promise<Record<string, unknown>>;

  exportMemories(opts?: {
    userId?: string | null;
    asOf?: Date | string | null;
    occurredFrom?: string | null;
    occurredTo?: string | null;
    memoryIds?: string[] | null;
    activeOnly?: boolean;
    includeSegments?: boolean;
    offset?: number;
    limit?: number;
    policyProfile?: PolicyProfile | null;
  }): Promise<Record<string, unknown>>;

  exportSegments(opts?: {
    userId?: string | null;
    asOf?: Date | string | null;
    offset?: number;
    limit?: number;
    policyProfile?: PolicyProfile | null;
  }): Promise<Record<string, unknown>>;

  exportEvidence(opts?: {
    userId?: string | null;
    asOf?: Date | string | null;
    recordIds?: string[] | null;
    expectedFingerprints?: Record<string, string> | null;
    memoryId?: string | null;
    refIndex?: number | null;
    expectedFingerprint?: string | null;
    policyProfile?: PolicyProfile | null;
  }): Promise<Record<string, unknown>>;
}
