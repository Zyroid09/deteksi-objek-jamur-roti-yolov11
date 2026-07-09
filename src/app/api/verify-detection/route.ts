type VerificationResult = {
  is_bread: boolean;
  has_visible_mold: boolean;
  decision: "accept" | "reject" | "uncertain";
  reason: string;
};

type VerifyRequest = {
  image?: string;
  label?: string;
  score?: number;
};

type GeminiResponse = {
  candidates?: Array<{
    content?: {
      parts?: Array<{ text?: string }>;
    };
  }>;
};

const imagePattern = /^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=]+)$/;
const geminiModel = "gemini-2.5-flash";

const isVerificationResult = (value: unknown): value is VerificationResult => {
  if (!value || typeof value !== "object") return false;
  const result = value as Record<string, unknown>;

  return (
    typeof result.is_bread === "boolean" &&
    typeof result.has_visible_mold === "boolean" &&
    ["accept", "reject", "uncertain"].includes(String(result.decision)) &&
    typeof result.reason === "string"
  );
};

const parseJsonObject = (text: string) => {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) return null;

  return JSON.parse(text.slice(start, end + 1)) as unknown;
};

export const runtime = "nodejs";

export async function POST(request: Request) {
  try {
    const apiKey = process.env.GEMINI_API_KEY ?? process.env.GOOGLE_API_KEY;
    if (!apiKey) {
      return Response.json(
        { error: "GEMINI_API_KEY belum diatur di .env.local." },
        { status: 500 },
      );
    }

    const body = (await request.json()) as VerifyRequest;
    const imageMatch = body.image?.match(imagePattern);

    if (!imageMatch || !body.label || typeof body.score !== "number") {
      return Response.json(
        { error: "Payload verifikasi tidak valid." },
        { status: 400 },
      );
    }

    const mediaType = imageMatch[1] === "image/jpg" ? "image/jpeg" : imageMatch[1];
    const imageData = imageMatch[2];
    const response = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${geminiModel}:generateContent?key=${apiKey}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [
            {
              role: "user",
              parts: [
                {
                  inline_data: {
                    mime_type: mediaType,
                    data: imageData,
                  },
                },
                {
                  text: `Periksa crop deteksi model YOLO. Label model: ${body.label}. Confidence: ${body.score.toFixed(3)}. Tentukan apakah crop ini benar bagian roti dan apakah ada jamur roti yang terlihat. Tolak objek non-roti. Untuk label Mold, accept hanya jika roti dan jamur terlihat. Untuk label Bread, accept jika roti terlihat. Jika ragu, pilih uncertain. Jawab hanya JSON: {"is_bread": boolean, "has_visible_mold": boolean, "decision": "accept" | "reject" | "uncertain", "reason": string}.`,
                },
              ],
            },
          ],
          generationConfig: {
            responseMimeType: "application/json",
            temperature: 0,
          },
        }),
      },
    );

    if (!response.ok) {
      return Response.json(
        { error: "Verifikasi Gemini gagal." },
        { status: response.status },
      );
    }

    const data = (await response.json()) as GeminiResponse;
    const text = data.candidates?.[0]?.content?.parts?.find((part) => part.text)?.text;
    const parsed = text ? parseJsonObject(text) : null;

    if (!isVerificationResult(parsed)) {
      return Response.json(
        { error: "Respons verifier tidak valid." },
        { status: 502 },
      );
    }

    const normalized: VerificationResult = {
      ...parsed,
      decision:
        parsed.decision === "accept" &&
        ((body.label === "Bread" && parsed.is_bread) ||
          (body.label === "Mold" && parsed.is_bread && parsed.has_visible_mold))
          ? "accept"
          : parsed.decision === "reject"
            ? "reject"
            : "uncertain",
    };

    return Response.json(normalized);
  } catch (error) {
    console.error("Verifikasi VLM gagal:", error);
    return Response.json(
      { error: "Verifikasi VLM gagal." },
      { status: 500 },
    );
  }
}
