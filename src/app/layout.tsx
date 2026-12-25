import type { Metadata, Viewport } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "@/styles/theme.css";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  variable: "--font-jakarta",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-jetbrains",
  display: "swap",
});

const appUrl = process.env.NEXT_PUBLIC_APP_URL || "https://xllama-server.vercel.app";

export const metadata: Metadata = {
  metadataBase: new URL(appUrl),
  title: {
    default: "xllama-server | Local AI Model Server & Quantization Workbench",
    template: "%s | xllama-server",
  },
  description:
    "Start a local AI model server, inspect GGUF memory budgets for Xbox Series X/S Dev Mode, train compact classifiers, run live inference, and export validated Int8 weight packs.",
  alternates: {
    canonical: "/",
  },
  openGraph: {
    type: "website",
    url: "/",
    siteName: "xllama-server",
    title: "xllama-server | Local AI Model Server Workbench",
    description:
      "Inspect GGUF hardware fit for Xbox Series X/S, train compact models, run live inference, and export verified Int8 artifacts.",
  },
  twitter: {
    card: "summary_large_image",
    title: "xllama-server | Local AI Model Server Workbench",
    description:
      "Local AI model training, Int8 quantization, GGUF VRAM inspection, inference, and verified export for console and edge hardware.",
  },
  robots: {
    index: true,
    follow: true,
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#F5F7F5",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${plusJakarta.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-[100svh] bg-canvas text-ink antialiased">{children}</body>
    </html>
  );
}
