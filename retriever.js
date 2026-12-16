// 检索层：BM25 + 标题加权 + 短语命中加权 + 覆盖度门控。
// 输出带块 ID 的命中列表，供下游生成与引用校验使用。
import { tokenize, tokenizeRaw, contentTerms, GENERIC_TERMS } from "./tokenize.js";

const K1 = 1.2;
const B = 0.75;

function termFrequencies(block) {
  // 正文词频 + 小节标题 2 倍 + 讲义标题 1 倍
  const tf = new Map();
  const bump = (text, weight) => {
    for (const term of tokenizeRaw(text)) {
      tf.set(term, (tf.get(term) ?? 0) + weight);
    }
  };
  bump(block.sectionTitle, 3);
  bump(block.docTitle, 1);
  bump(block.text, 1);
  return tf;
}

export class Retriever {
  constructor(blocks) {
    this.blocks = blocks;
    this.docs = blocks.map((block) => {
      const tf = termFrequencies(block);
      const length = Math.max(1, tokenizeRaw(block.text).length);
      // 标题词单独存一份：标题命中是最强的主题信号，用于补偿「口语问法 vs 书面标题」的落差
      const titleTerms = new Set([...tokenizeRaw(block.sectionTitle), ...tokenizeRaw(block.docTitle)]);
      return { block, tf, titleTerms, length };
    });
    this.avgLength =
      this.docs.reduce((sum, d) => sum + d.length, 0) / Math.max(1, this.docs.length);

    // 文档频率（用于 IDF）
    this.df = new Map();
    for (const doc of this.docs) {
      for (const term of doc.tf.keys()) {
        this.df.set(term, (this.df.get(term) ?? 0) + 1);
      }
    }
    this.N = this.docs.length;
    this.vocabSize = this.df.size;

    // 词表外（OOV）词的 IDF 取值：用词表平均 IDF 做中等惩罚。
    // 若给 0，未见过的问题词就不会进入覆盖度分母，导致跨主题问题也能拿到 100% 覆盖；
    // 若给最大值，又会让所有带口语虚词的问题被误拒。
    let idfSum = 0;
    for (const term of this.df.keys()) {
      idfSum += Math.log(1 + (this.N - (this.df.get(term) ?? 0) + 0.5) / ((this.df.get(term) ?? 0) + 0.5));
    }
    this.idfUnknown = this.df.size ? idfSum / this.df.size : 1;
  }

  idf(term) {
    const df = this.df.get(term) ?? 0;
    if (df === 0) return this.idfUnknown;
    return Math.log(1 + (this.N - df + 0.5) / (df + 0.5));
  }

  /**
   * @param {string} query 检索语句（可包含上一轮主题词）
   * @param {{max?:number, minCoverage?:number}} opts
   */
  search(query, { max = 8 } = {}) {
    // 注意：必须用带权重的 tokenize（含同义词扩展），否则同义词表形同虚设。
    const weighted = tokenize(query);
    const unique = [...weighted.keys()];
    if (unique.length === 0) {
      return { hits: [], coverage: 0, unionCoverage: 0, topScore: 0, queryTerms: [], missing: [] };
    }

    const weightOf = (term) => weighted.get(term) ?? 0;
    const totalIdf = unique.reduce((s, t) => s + (this.idf(t) || 0) * weightOf(t), 0) || 1;
    // 问题的「主题词」：去掉课程/资料这类通用词后剩下的实词。
    // 命中主题词的数量是判断「资料到底讲没讲这个」的关键信号——
    // 只有一个词偶然命中（如「修电脑」命中违约责任里的一个举例）不等于资料涵盖该主题。
    const salientQuery = unique.filter((t) => weightOf(t) >= 0.9 && !GENERIC_TERMS.has(t));
    const normalizedQuery = query.replace(/\s+/g, "").toLowerCase();
    // 引号里的片段通常是「找这句原话」，命中它比普通词匹配强得多
    const quoted = [...query.matchAll(/[「『"“]([^」』"”]{4,})[」』"”]/g)].map((m) => m[1].replace(/\s+/g, "").toLowerCase());

    const scored = this.docs.map((doc) => {
      let score = 0;
      let matchedIdf = 0;
      let titleHits = 0;
      const matched = [];
      for (const term of unique) {
        const tf = doc.tf.get(term);
        if (!tf) continue;
        const idf = this.idf(term);
        const w = weightOf(term);
        score += (w * idf * (tf * (K1 + 1))) / (tf + K1 * (1 - B + (B * doc.length) / this.avgLength));
        matchedIdf += idf * w;
        // 该词出现在标题里 → 主题命中，额外加权（解决「卡在哪几个环节」↔「延迟构成」这类落差）
        if (doc.titleTerms.has(term)) {
          score += 1.5 * idf * w;
          titleHits += 1;
        }
        matched.push(term);
      }
      // 短语命中：整段查询（去空格）出现在块内，直接加权——这是最可靠的强信号
      const flatText = `${doc.block.sectionTitle}${doc.block.text}`.replace(/\s+/g, "").toLowerCase();
      if (normalizedQuery.length >= 4 && flatText.includes(normalizedQuery)) score += 4;
      for (const qp of quoted) if (flatText.includes(qp)) score += 6;

      // 模糊兜底：去掉一个字的变体命中，低权重（应对错别字）
      if (score === 0 && normalizedQuery.length >= 4) {
        for (let i = 0; i < normalizedQuery.length; i++) {
          const variant = normalizedQuery.slice(0, i) + normalizedQuery.slice(i + 1);
          if (variant.length >= 3 && flatText.includes(variant)) {
            score += 0.6;
            break;
          }
        }
      }

      return {
        block: doc.block,
        score,
        coverage: matchedIdf / totalIdf,
        matchedIdf,
        titleHits,
        matched,
        salientMatched: salientQuery.filter((t) => matched.includes(t)).length,
        // 同义词命中也算主题证据：「切成一小段一小段」靠同义词落到「切块」上，
        // 不算它就会把这种口语问法误判成资料没讲。
        synonymMatched: unique.filter((t) => weightOf(t) < 0.9 && matched.includes(t)).length,
        // 主题证据：标题命中（这块就是讲这个的）、两个以上主题词命中，或两个以上同义词命中。
        // 用来把「同词不同意的偶然命中」挡在门外，避免拿别讲的举例当成本讲答案。
        topical:
          titleHits >= 1 ||
          salientQuery.filter((t) => matched.includes(t)).length >= 2 ||
          unique.filter((t) => weightOf(t) < 0.9 && matched.includes(t)).length >= 2,
      };
    });

    const hits = scored
      .filter((h) => h.score > 0)
      .sort((a, b) => b.score - a.score || a.block.id.localeCompare(b.block.id))
      .slice(0, max);

    const best = hits[0];
    const missing = unique.filter((t) => !(best?.matched ?? []).includes(t));

    // 联合覆盖度：前若干命中合起来覆盖了多少查询权重。
    // 单块覆盖度对「跨章节」问题过于苛刻，因此门控用联合覆盖度，单块覆盖度只作参考。
    const unionTerms = new Set();
    for (const hit of hits.slice(0, 5)) for (const term of hit.matched) unionTerms.add(term);
    const unionIdf = [...unionTerms].reduce((s, t) => s + (this.idf(t) || 0) * weightOf(t), 0);
    const unionCoverage = unionIdf / totalIdf;

    // 显著的「词表外专名/术语」：拉丁词（≥3 字符）在资料里完全没有出现。
    // 这是「知识缺失」最干净的信号——课程讲 Kubernetes 就一定会有这个词。
    const oovSalient = unique.filter(
      (t) => weightOf(t) >= 0.9 && /^[a-z][a-z0-9+#._-]{2,}$/.test(t) && !this.df.has(t),
    );

    return {
      hits,
      coverage: best?.coverage ?? 0,
      unionCoverage,
      bestMatchIdf: best?.matchedIdf ?? 0,
      topScore: best?.score ?? 0,
      topical: best?.topical ?? false,
      salientQuery: salientQuery.length,
      queryTerms: unique,
      missing,
      oovSalient,
    };
  }
}

/**
 * 从命中里挑出送进模型的块：去重、压长度、限制数量。
 * 同一讲最多 2 块，避免一段资料霸占全部引用名额。
 */
/** 截断时尽量保留「方向 A / 方向 B」两侧，避免对比题资料只剩一侧。 */
export function excerptForContext(text, maxChars = 520) {
  const raw = String(text ?? "");
  if (raw.length <= maxChars) return raw;

  // 口语对比模板足够短且双侧齐全时优先保留
  const oralIdx = raw.search(/###\s*口语对比/);
  if (oralIdx >= 0) {
    const rest = raw.slice(oralIdx + 1);
    const oralEnd = rest.search(/\n###\s/);
    const oralBlock = oralEnd >= 0 ? raw.slice(oralIdx, oralIdx + 1 + oralEnd) : raw.slice(oralIdx);
    if (
      oralBlock.length <= maxChars &&
      /方向A|方向\s*A/.test(oralBlock) &&
      /方向B|方向\s*B/.test(oralBlock)
    ) {
      return oralBlock.trim();
    }
  }

  const aIdx = raw.search(/###\s*方向\s*A/);
  const bIdx = raw.search(/###\s*方向\s*B/);
  if (aIdx >= 0 && bIdx > aIdx) {
    const headerBudget = Math.min(160, aIdx);
    const header = raw.slice(0, headerBudget).trim();
    const aPart = raw.slice(aIdx, bIdx).trim();
    const afterB = raw.slice(bIdx);
    const antiIdx = afterB.search(/###\s*一句话防说反/);
    const bPart = (antiIdx >= 0 ? afterB.slice(0, antiIdx) : afterB).trim();
    const anti = antiIdx >= 0 ? afterB.slice(antiIdx).trim() : "";
    const pack = (...parts) => {
      let out = "";
      for (const p of parts) {
        if (!p) continue;
        const next = out ? `${out}\n\n${p}` : p;
        if (next.length > maxChars) break;
        out = next;
      }
      return out || raw.slice(0, maxChars);
    };
    let body = pack(aPart, bPart, anti.slice(0, 120));
    if (body.length + header.length + 2 <= maxChars) body = `${header}\n\n${body}`;
    return body.length < raw.length ? `${body}…` : body;
  }

  return `${raw.slice(0, maxChars)}…`;
}

export function selectContext(hits, { maxBlocks = 4, maxChars = 520 } = {}) {
  const chosen = [];
  const perDoc = new Map();
  for (const hit of hits) {
    const used = perDoc.get(hit.block.docId) ?? 0;
    if (used >= 2) continue;
    const text = excerptForContext(hit.block.text, maxChars);
    chosen.push({ ...hit, excerpt: text });
    perDoc.set(hit.block.docId, used + 1);
    if (chosen.length >= maxBlocks) break;
  }
  return chosen;
}

/** 用答案的内容词与命中块的重合度做一次轻量支撑度检查。 */
export function supportRatio(answer, blocks) {
  const answerTerms = contentTerms(answer);
  if (answerTerms.size === 0) return 1;
  const pool = new Set();
  for (const block of blocks) {
    for (const term of contentTerms(`${block.sectionTitle} ${block.text}`)) pool.add(term);
  }
  let hit = 0;
  for (const term of answerTerms) if (pool.has(term)) hit += 1;
  return hit / answerTerms.size;
}
