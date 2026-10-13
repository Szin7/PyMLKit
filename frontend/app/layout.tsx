import type { Metadata } from "next";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/500.css";
import "@fontsource/ibm-plex-sans/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./globals.css";
import Navigation from "@/components/navigation";
export const metadata: Metadata = {
  title: "PyMLKit — a machine learning workbench",
  description:
    "Seven ML algorithms built in Python and NumPy. Inspect the math, run an experiment, compare the results.",
};
export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <a className="skip-link" href="#content">
          Skip to content
        </a>
        <Navigation />
        <div id="content">{children}</div>
        <footer className="footer">
          <span>
            PyMLKit{" "}
            <span className="muted">/ A small library, understood deeply.</span>
          </span>
          <span>Python + NumPy · V1</span>
        </footer>
      </body>
    </html>
  );
}
