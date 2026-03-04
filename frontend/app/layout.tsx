import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Decisio | Decision Intelligence",
  description: "AI-powered decision intelligence for business data",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen bg-slate-950 text-slate-100 font-sans">
        {children}
      </body>
    </html>
  );
}
