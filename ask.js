import fs from "node:fs";
import readline from "node:readline";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

function cosineSimilarity(vecA, vecB) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecA[i] * vecA[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function getEmbedding(text) {
  const response = await ai.models.embedContent({
    model: "gemini-embedding-001",
    contents: text,
  });
  return response.embeddings[0].values;
}

async function askQuestion(question) {
  const vectorStore = JSON.parse(fs.readFileSync("./vectors.json", "utf-8"));
  const questionEmbedding = await getEmbedding(question);

  const scoredChunks = vectorStore.map((item) => ({
    text: item.text,
    score: cosineSimilarity(questionEmbedding, item.embedding),
  }));

  scoredChunks.sort((a, b) => b.score - a.score);
  const topChunks = scoredChunks.slice(0, 3);
  const context = topChunks.map((c) => c.text).join("\n---\n");

  const prompt = `Answer the question using ONLY the context below. If the answer is not in the context, say "I couldn't find that in the document."

Context:
${context}

Question: ${question}`;

  const response = await ai.models.generateContent({
    model: "gemini-3.5-flash-lite",
    contents: prompt,
  });

  console.log("\nAnswer:\n", response.text);
  console.log(`\n(Top match score: ${topChunks[0].score.toFixed(4)})\n`);
}

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
rl.question("Ask a question about your document: ", async (q) => {
  await askQuestion(q);
  rl.close();
});
