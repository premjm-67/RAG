import fs from "node:fs";
import { readFile } from "node:fs/promises";
import dotenv from "dotenv";
import { PDFParse } from "pdf-parse";
import { GoogleGenAI } from "@google/genai";

dotenv.config();
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

async function extractPdfText(filePath) {
  const buffer = await readFile(filePath);
  const parser = new PDFParse({ data: buffer });
  try {
    const result = await parser.getText();
    return result.text;
  } finally {
    await parser.destroy();
  }
}

function chunkText(text, chunkSize = 800, overlap = 100) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    chunks.push(text.slice(start, start + chunkSize));
    start += chunkSize - overlap;
  }
  return chunks;
}

async function getEmbedding(text) {
  const response = await ai.models.embedContent({
    model: "gemini-embedding-001",
    contents: text,
  });
  return response.embeddings[0].values;
}

async function main() {
  const rawText = await extractPdfText("./data/document.pdf");
  console.log(`Extracted ${rawText.length} characters.`);

  if (!rawText.trim()) {
    throw new Error("No text extracted. Make sure document.pdf is not a scanned image.");
  }

  const chunks = chunkText(rawText);
  console.log(`Split into ${chunks.length} chunks.`);

  const vectorStore = [];
  for (let i = 0; i < chunks.length; i++) {
    const embedding = await getEmbedding(chunks[i]);
    vectorStore.push({ id: i, text: chunks[i], embedding });
    console.log(`Embedded chunk ${i + 1}/${chunks.length}`);
  }

  fs.writeFileSync("./vectors.json", JSON.stringify(vectorStore, null, 2));
  console.log("Done! Saved embeddings to vectors.json");
}

main();