import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { GoogleGenAI } from "@google/genai";

// ─── Paths ────────────────────────────────────────────────────────────────────
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");
const POSTS_DIR = path.join(ROOT, "src", "content", "posts");
const CACHE_DIR = path.join(ROOT, ".ai-images");

// ─── Models ───────────────────────────────────────────────────────────────────
const DISTILL_MODEL = "gemini-3-flash-preview"; // The cheap context reader
const BRIEF_MODEL = "gemini-2.5-pro";     // The art director
const IMAGE_MODEL = "gemini-3.1-flash-image-preview"; // The artist. Can also use "gemini-3-pro-image-preview"

// ─── CLI flags ────────────────────────────────────────────────────────────────
const FORCE = process.argv.includes("--force");
const BRIEF_ONLY = process.argv.includes("--brief-only");

const slugIdx = process.argv.indexOf("--slug");
const TARGET_SLUG = slugIdx !== -1 ? process.argv[slugIdx + 1] : null;

// ─── Load .env manually ───────────────────────────────────────────────────────
function loadEnv() {
    const envPath = path.join(ROOT, ".env");
    if (!fs.existsSync(envPath)) return;

    const lines = fs.readFileSync(envPath, "utf-8").split("\n");
    for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith("#")) continue;
        const eqIdx = trimmed.indexOf("=");
        if (eqIdx === -1) continue;
        const key = trimmed.slice(0, eqIdx).trim();
        const valRaw = trimmed.slice(eqIdx + 1).trim();
        const val = valRaw.replace(/^["']|["']$/g, "");
        if (!process.env[key]) process.env[key] = val;
    }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function safeMkdir(dir) {
    fs.mkdirSync(dir, { recursive: true });
}

function readJsonIfExists(p) {
    if (!fs.existsSync(p)) return null;
    try {
        return JSON.parse(fs.readFileSync(p, "utf-8"));
    } catch {
        return null;
    }
}

function writeJson(p, data) {
    fs.writeFileSync(p, `${JSON.stringify(data, null, 2)}\n`);
}

function extractJsonFromText(text) {
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start === -1 || end === -1 || end <= start) return null;
    try {
        return JSON.parse(text.slice(start, end + 1));
    } catch {
        return null;
    }
}

function clampArray(arr, maxLen) {
    if (!Array.isArray(arr)) return [];
    return arr.filter(Boolean).slice(0, maxLen);
}

function stripMdxNoise(mdx) {
    return mdx
        .replace(/```[\s\S]*?```/g, " [CODE BLOCK] ")
        .replace(/!\[[^\]]*]\([^)]*\)/g, " [IMAGE] ")
        .replace(/\[([^\]]+)]\([^)]*\)/g, "$1") // Links -> text
        .replace(/<[^>]*>/g, " ") // HTML tags
        .replace(/\s+/g, " ")
        .trim();
}

// ─── Stage 1: Distill Content (Gemini Flash) ──────────────────────────────
async function distillArticle(ai, content) {
    // We can feed Flash significantly more text.
    // Let's cap it at ~25k chars to be safe but thorough.
    const cleanText = stripMdxNoise(content).slice(0, 25000);

    const prompt = [
        "Analyze the following blog post text.",
        "Your goal: Extract the 'Visual Context' for a technical illustrator.",
        "",
        "Please identify:",
        "1. The Core Subject (What is explicitly happening? e.g. 'Script deleting files', 'Building a dataset').",
        "2. Concrete Objects (List physical/UI things mentioned: 'Servers', 'Python logo', 'Spreadsheet', 'Robotic Arm').",
        "3. The Vibe (e.g. 'Frustrated rant', 'Clean tutorial', 'Theoretical deep-dive').",
        "",
        "Output a dense paragraph of text summarizing these visual ingredients.",
        "Do not interpret. Do not use metaphors. Just facts.",
        "",
        `TEXT:\n${cleanText}`,
    ].join("\n");

    try {
        const res = await ai.models.generateContent({
            model: DISTILL_MODEL,
            contents: prompt,
            config: { temperature: 0.1 }, // Deterministic
        });
        return res.candidates?.[0]?.content?.parts?.[0]?.text || "";
    } catch (e) {
        console.warn("  ⚠️  Distillation failed, falling back to raw text excerpt.");
        return cleanText.slice(0, 1500); // Fallback
    }
}

// ─── Stage 2: Generate Visual Brief (Gemini 2.5 Pro) ──────────────────────────
async function generateVisualBrief(ai, post) {
    const outDir = path.join(CACHE_DIR, post.slug);
    safeMkdir(outDir);

    const briefPath = path.join(outDir, "brief.json");
    if (!FORCE && !TARGET_SLUG) {
        const cached = readJsonIfExists(briefPath);
        if (cached) return cached;
    }

    const topics = [...post.categories, ...post.tags].filter(Boolean).slice(0, 8);

    // NEW: Distill the article first
    console.log(`  🧠 Distilling context for "${post.title}" using ${DISTILL_MODEL}...`);
    const contextSummary = await distillArticle(ai, post.content);

    // YOUR EXACT PROMPT (Unchanged)
    const prompt = [
        "You are a technical illustrator for a blog.",
        "Read the article excerpt and describe a literal, direct visual of its subject matter.",
        "A clean 16:9 hero image. It MUST be obvious. You MUST be immediately able to tell what the image is about or for.",
        "",
        "IMPORTANT:",
        "- Do NOT quote or reuse distinctive phrases from the excerpt.",
        "- Do NOT include any article text in the output.",
        "- Keep it minimal: max 3 objects total (1 primary + up to 2 motifs).",
        "",
        "Return ONLY valid JSON (no markdown, no commentary).",
        "",
        `TITLE: ${post.title}`,
        post.description ? `DESCRIPTION: ${post.description}` : "",
        topics.length ? `TOPICS: ${topics.join(", ")}` : "",
        // Replacing raw regex excerpt with smart distilled context
        `EXCERPT (Visual Context Summary):\n${contextSummary}`,
        "",
        "JSON schema:",
        "{",
        '  "primaryConcept": "6–12 words describing what to literally draw",',
        '  "motifs": ["0–2 supporting concrete objects"],',
        '  "setting": "simple setting/background idea",',
        '  "composition": "one line layout instruction",',
        '  "palette": ["3–5 colour names"],',
        '  "styleNotes": ["2–4 short style constraints"],',
        '  "negative": ["things to avoid"]',
        "}",
        "",
        "Rules for primaryConcept:",
        "- No abstract stuff.",
    ].filter(Boolean).join("\n");

    const res = await ai.models.generateContent({
        model: BRIEF_MODEL,
        contents: prompt,
        config: { temperature: 0.8 }, // Kept your temp setting
    });

    const text = res.candidates?.[0]?.content?.parts
        ?.map((p) => p.text || "")
        .join("")
        .trim();

    const parsed = (text && extractJsonFromText(text)) || null;

    const brief = normaliseBrief(parsed, post);
    brief.distilledContext = contextSummary; // Save this for debugging so you can see what Flash saw
    brief.imagePrompt = buildImagePrompt(post, brief);
    writeJson(briefPath, brief);
    return brief;
}

function normaliseBrief(maybeBrief, post) {
    const fallback = {
        primaryConcept: "minimalist technical abstract composition",
        motifs: [],
        setting: "clean solid background",
        composition: "centered",
        palette: ["slate", "white", "black"],
        styleNotes: ["flat vector"],
        negative: [],
    };

    if (!maybeBrief || typeof maybeBrief !== "object") {
        return { ...fallback, source: "fallback", postTitle: post.title };
    }

    const brief = {
        primaryConcept: maybeBrief.primaryConcept || fallback.primaryConcept,
        motifs: clampArray(maybeBrief.motifs, 2),
        setting: maybeBrief.setting || fallback.setting,
        composition: maybeBrief.composition || fallback.composition,
        palette: clampArray(maybeBrief.palette, 5),
        styleNotes: clampArray(maybeBrief.styleNotes, 4),
        negative: clampArray(maybeBrief.negative, 16),
        source: "model",
        postTitle: post.title,
    };

    // Always enforce core negatives
    const enforced = ["no text", "no letters", "no numbers", "no watermarks"];
    const set = new Set([...brief.negative, ...enforced].map(s => String(s).trim().toLowerCase()));
    brief.negative = [...set];

    return brief;
}

// ─── Stage 3: Image Generation (Gemini 3 Pro) ─────────────────────────────────
function buildImagePrompt(post, brief) {
    // YOUR EXACT IMAGE PROMPT LOGIC (Unchanged)
    const motifs = clampArray(brief.motifs, 2);
    const palette = clampArray(brief.palette, 5).join(", ");
    const styleNotes = clampArray(brief.styleNotes, 6).join("; ");
    const negatives = clampArray(brief.negative, 32).join("; ");

    const lines = [
        "Create a clean 16:9 blog hero image as a modern editorial flat",
        "vector illustration.",
        "",
        `Meaning to convey (do NOT render as text): "${post.title}"`,
        "",
        "VISUAL METAPHOR (keep it obvious and minimal):",
        `- Primary concept: ${brief.primaryConcept}`,
        motifs.length ? `- Supporting motifs (max 2): ${motifs.join(", ")}` : "",
        `- Setting: ${brief.setting}`,
        "",
        "COMPOSITION:",
        `- ${brief.composition}`,
        "- Single focal point, generous negative space, uncluttered background.",
        "",
        "STYLE:",
        "- Flat 2D vector, crisp outlines, minimal shading, consistent icon style.",
        styleNotes ? `- Notes: ${styleNotes}` : "",
        `- Colour palette (3–5 colours max): ${palette}`,
        "",
        "STRICT RULES:",
        "- No text, no typography, no letters, no numbers, no symbols that look",
        "  like writing.",
        "- Do not add extra random elements. Max 3 objects total.",
        "",
        "NEGATIVE PROMPTS:",
        `- ${negatives}`,
    ];

    return lines.filter(Boolean).join("\n");
}

async function generateImage(ai, post) {
    const outDir = path.join(CACHE_DIR, post.slug);
    safeMkdir(outDir);

    const brief = await generateVisualBrief(ai, post);

    if (BRIEF_ONLY) {
        console.log(`  🧾 Brief-only: .ai-images/${post.slug}/brief.json`);
        return;
    }

    const prompt = brief.imagePrompt; // Pre-built in generateVisualBrief

    console.log(`  🎨 Generating image for "${post.title}"…`);
    console.log(`     Using brief: ${brief.primaryConcept}`);

    const response = await ai.models.generateContent({
        model: IMAGE_MODEL,
        contents: prompt,
        config: {
            responseModalities: ["Image"],
            imageConfig: { aspectRatio: "16:9" },
        },
    });

    const parts = response.candidates?.[0]?.content?.parts || [];
    for (const part of parts) {
        if (!part.inlineData?.data) continue;

        const buffer = Buffer.from(part.inlineData.data, "base64");
        const imagePath = path.join(outDir, "hero.png");
        fs.writeFileSync(imagePath, buffer);

        const metadata = {
            postSlug: post.slug,
            postTitle: post.title,
            briefModel: BRIEF_MODEL,
            distillModel: DISTILL_MODEL,
            imageModel: IMAGE_MODEL,
            generatedAt: new Date().toISOString(),
            aspectRatio: "16:9",
            sizeBytes: buffer.length,
            promptVersion: 3,
        };

        writeJson(path.join(outDir, "metadata.json"), metadata);
        console.log(
            `  ✅ Saved: .ai-images/${post.slug}/hero.png ` +
            `(${(buffer.length / 1024).toFixed(1)} KB)`
        );
        return;
    }
    throw new Error("No image returned.");
}

// ─── Main ─────────────────────────────────────────────────────────────────────
function getPostsNeedingImages(force = false, targetSlug = null) {
    const files = fs.readdirSync(POSTS_DIR).filter((f) => /\.mdx?$/.test(f));
    const posts = [];
    let targetFound = false;

    for (const file of files) {
        const slug = path.basename(file, path.extname(file));
        if (targetSlug && slug !== targetSlug) continue;
        if (targetSlug) targetFound = true;

        const filePath = path.join(POSTS_DIR, file);
        const raw = fs.readFileSync(filePath, "utf-8");
        const { data, content } = matter(raw);

        if (targetSlug && data.image !== "useAI") {
            throw new Error(`Target slug "${slug}" exists but does not have 'image: "useAI"'.`);
        }
        if (data.image !== "useAI") continue;

        const outDir = path.join(CACHE_DIR, slug);
        const cachedImage = path.join(outDir, "hero.png");

        if (!force && fs.existsSync(cachedImage) && !targetSlug) {
            console.log(`  ⏭  ${slug} — cached, skipping`);
            continue;
        }

        posts.push({
            slug,
            title: data.title || slug,
            description: data.description || "",
            tags: Array.isArray(data.tags) ? data.tags : [],
            categories: Array.isArray(data.categories) ? data.categories : [],
            content,
        });
    }

    if (targetSlug && !targetFound) {
        throw new Error(`Target slug "${targetSlug}" not found.`);
    }
    return posts;
}

async function main() {
    loadEnv();
    if (!process.env.GEMINI_API_KEY) {
        console.error("❌ GEMINI_API_KEY missing.");
        process.exit(1);
    }

    console.log("\n🖼️  AI Hero Image Generator (3-Stage Pipeline)\n");

    const posts = getPostsNeedingImages(FORCE, TARGET_SLUG);
    if (posts.length === 0) {
        console.log("  Nothing to generate.\n");
        return;
    }

    console.log(`  Found ${posts.length} post(s) needing work.\n`);
    const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
    const queue = [...posts];
    const defaultConcurrency = Math.min(5, Math.max(1, os.cpus().length - 1));
    const CONCURRENCY = Math.min(defaultConcurrency, posts.length);

    console.log(`  🚀 Starting ${CONCURRENCY} parallel worker(s)...\n`);

    const workerFn = async () => {
        while (queue.length > 0) {
            const post = queue.shift();
            try {
                await generateImage(ai, post);
            } catch (err) {
                console.error(`  ❌ Failed for "${post.title}": ${err.message}`);
            }
        }
    };

    await Promise.all(Array.from({ length: CONCURRENCY }, () => workerFn()));
    console.log("\n🏁 Done.\n");
}

main();
