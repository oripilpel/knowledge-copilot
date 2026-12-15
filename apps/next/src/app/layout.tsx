import type { Metadata } from "next";
import type { ReactNode } from "react";
import "@copilot/ui/styles.css";

export const metadata: Metadata = {
  title: "Knowledge Copilot",
  description: "Cited answers from company documents, with an evaluation dashboard.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
