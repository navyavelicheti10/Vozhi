import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Vozhi – India's Intelligent Benefits Orchestrator",
  description:
    "Discover government schemes and review supporting evidence using text, documents, and multilingual voice services.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        {children}
      </body>
    </html>
  );
}
