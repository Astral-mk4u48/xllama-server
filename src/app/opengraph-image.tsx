import { ImageResponse } from "next/og";

export const runtime = "edge";
export const alt = "xllama-server Local AI Model Server Workbench";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OgImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          backgroundColor: "#F5F7F5",
          color: "#131715",
          padding: "64px",
          fontFamily: "sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "18px" }}>
          <div
            style={{
              width: "44px",
              height: "44px",
              borderRadius: "8px",
              backgroundColor: "#131715",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: "#FFFFFF",
              fontSize: "22px",
              fontWeight: 700,
            }}
          >
            XL
          </div>
          <span style={{ fontSize: "28px", fontWeight: 700, letterSpacing: "-0.02em" }}>
            xllama-server
          </span>
          <span
            style={{
              marginLeft: "auto",
              padding: "8px 16px",
              borderRadius: "6px",
              backgroundColor: "#106D2B",
              color: "#FFFFFF",
              fontSize: "18px",
              fontWeight: 600,
            }}
          >
            Local AI Runtime
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "20px", maxWidth: "960px" }}>
          <div style={{ fontSize: "54px", fontWeight: 700, lineHeight: 1.1, letterSpacing: "-0.03em" }}>
            Local AI Server & Model Quantization Workbench
          </div>
          <div style={{ fontSize: "26px", color: "#515B55", lineHeight: 1.4 }}>
            Upload datasets or GGUF headers, train compact classifiers, run live inference, and
            export verified Int8 model packs tuned for Xbox Series X/S Dev Mode.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "32px",
            borderTop: "2px solid #D6DCD7",
            paddingTop: "24px",
            fontSize: "20px",
            color: "#515B55",
          }}
        >
          <span>Series X: 13.5 GB Usable / 560 GB/s</span>
          <span>Series S: 8.0 GB Usable / 224 GB/s</span>
          <span>Exports: .xllm.json / .q8.bin / .toml</span>
        </div>
      </div>
    ),
    { ...size }
  );
}
