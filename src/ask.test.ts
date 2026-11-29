import { describe, expect, it, vi } from 'vitest';
import type Anthropic from '@anthropic-ai/sdk';
import {
  ASK_MODEL,
  askForSkills,
  gatherCandidates,
  installCommandFor,
  parseAskOptions,
  readCandidates,
  type AskDeps,
} from './ask.ts';
import type { SearchSkill } from './find.ts';

function message(
  json: unknown,
  stop_reason: Anthropic.Beta.BetaMessage['stop_reason'] = 'end_turn'
): Anthropic.Beta.BetaMessage {
  return {
    stop_reason,
    content: [{ type: 'text', text: JSON.stringify(json) }],
  } as unknown as Anthropic.Beta.BetaMessage;
}

function skill(name: string, installs: number, source = 'owner/repo'): SearchSkill {
  return { name, slug: `${source}/${name}`, source, installs };
}

function makeDeps(overrides: Partial<AskDeps> = {}): AskDeps {
  return {
    createMessage: vi.fn(),
    search: vi.fn().mockResolvedValue([]),
    readSkillMd: vi.fn().mockResolvedValue(null),
    ...overrides,
  };
}

describe('parseAskOptions', () => {
  it('joins the request and applies defaults', () => {
    expect(parseAskOptions(['review', 'my', 'PRs'])).toEqual({
      request: 'review my PRs',
      options: { limit: 3, json: false },
      errors: [],
    });
  });

  it('reads --owner, --limit and --json', () => {
    const { options, errors } = parseAskOptions([
      'deploy',
      '--owner',
      'Vercel',
      '--limit=5',
      '--json',
    ]);
    expect(errors).toEqual([]);
    expect(options).toEqual({ owner: 'vercel', limit: 5, json: true });
  });

  it('rejects a bad limit and unknown options', () => {
    const { errors } = parseAskOptions(['x', '--limit', '0', '--nope']);
    expect(errors.map((e) => e.message)).toEqual([
      'Unknown option: --nope',
      '--limit must be a whole number from 1 to 10',
    ]);
  });
});

describe('gatherCandidates', () => {
  it('merges queries, ranking skills found by more queries first', async () => {
    const a = skill('a', 10);
    const b = skill('b', 5000);
    const c = skill('c', 50);
    const search = vi.fn(async (q: string) => (q === 'one' ? [a, b] : [a, c]));
    const { candidates, total } = await gatherCandidates(['one', 'two'], makeDeps({ search }));
    expect(candidates.map((s) => s.name)).toEqual(['a', 'b', 'c']);
    expect(total).toBe(3);
  });

  it('keeps going when one search fails', async () => {
    const search = vi
      .fn()
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce([skill('ok', 1)]);
    const { candidates } = await gatherCandidates(['x', 'y'], makeDeps({ search }));
    expect(candidates.map((s) => s.name)).toEqual(['ok']);
  });
});

describe('readCandidates', () => {
  it('pulls the description and body excerpt from SKILL.md', async () => {
    const readSkillMd = vi
      .fn()
      .mockResolvedValue(
        '---\nname: pr\ndescription: Reviews pull requests\n---\n# PR review\nSteps'
      );
    const [candidate] = await readCandidates([skill('pr', 1)], makeDeps({ readSkillMd }));
    expect(candidate!.description).toBe('Reviews pull requests');
    expect(candidate!.excerpt).toBe('# PR review\nSteps');
  });

  it('leaves a candidate as-is when its SKILL.md cannot be read', async () => {
    const [candidate] = await readCandidates([skill('pr', 1)], makeDeps());
    expect(candidate).toEqual(skill('pr', 1));
  });
});

describe('askForSkills', () => {
  it('plans, searches, reads and ranks, keeping only real candidates', async () => {
    const pr = skill('pr-review', 12_000, 'acme/skills');
    const lint = skill('lint', 40, 'acme/skills');
    const createMessage = vi
      .fn()
      .mockResolvedValueOnce(message({ queries: ['PR Review', 'code review', 'pr review'] }))
      .mockResolvedValueOnce(
        message({
          summary: 'Start with pr-review.',
          picks: [
            { id: 'acme/skills/pr-review', reason: 'Reviews pull requests.' },
            { id: 'made/up/skill', reason: 'Hallucinated.' },
            { id: 'acme/skills/pr-review', reason: 'Duplicate.' },
          ],
        })
      );
    const search = vi.fn().mockResolvedValue([pr, lint]);
    const deps = makeDeps({ createMessage, search });

    const result = await askForSkills('help me review PRs', { limit: 3, json: false }, deps);

    expect(result.queries).toEqual(['pr review', 'code review']);
    expect(search).toHaveBeenCalledTimes(2);
    expect(result.summary).toBe('Start with pr-review.');
    expect(result.recommendations).toHaveLength(1);
    expect(result.recommendations[0]).toMatchObject({
      reason: 'Reviews pull requests.',
      installCommand: 'npx skills add acme/skills --skill pr-review',
      url: 'https://skills.sh/acme/skills/pr-review',
    });

    const rankCall = createMessage.mock.calls[1]![0] as Anthropic.Beta.MessageCreateParams;
    expect(rankCall.model).toBe(ASK_MODEL);
    expect(rankCall.output_config?.format?.type).toBe('json_schema');
    expect(JSON.stringify(rankCall.messages)).toContain('acme/skills/lint');
  });

  it('skips ranking when nothing is found', async () => {
    const createMessage = vi.fn().mockResolvedValueOnce(message({ queries: ['obscure'] }));
    const result = await askForSkills(
      'something obscure',
      { limit: 3, json: false },
      makeDeps({ createMessage })
    );
    expect(result.recommendations).toEqual([]);
    expect(createMessage).toHaveBeenCalledTimes(1);
  });

  it('falls back to the raw request when the plan is empty', async () => {
    const createMessage = vi.fn().mockResolvedValueOnce(message({ queries: [] }));
    const search = vi.fn().mockResolvedValue([]);
    await askForSkills('Docker', { limit: 3, json: false }, makeDeps({ createMessage, search }));
    expect(search).toHaveBeenCalledWith('docker', undefined);
  });

  it('reports a refusal as a diagnostic', async () => {
    const createMessage = vi.fn().mockResolvedValueOnce(message({}, 'refusal'));
    await expect(
      askForSkills('x', { limit: 3, json: false }, makeDeps({ createMessage }))
    ).rejects.toThrow('Claude could not plan the search: the request was declined');
  });
});

describe('installCommandFor', () => {
  it('falls back to the slug when there is no source', () => {
    expect(installCommandFor({ name: 'x', slug: 'o/r/x', source: '', installs: 0 })).toBe(
      'npx skills add o/r/x --skill x'
    );
  });
});
