import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Script from "next/script";
import "./globals.css";

import { AccountMenu } from "@/components/account-menu";
import { AuthGate } from "@/components/auth-gate";
import { AuthProvider } from "@/components/auth-provider";

// The theme reads --font-sans (globals.css), so that is the name to define.
const geistSans = Geist({
  variable: "--font-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Kairos",
  description: "A spoken companion that sharpens your judgment instead of replacing it.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    // Dark is the only theme: the shadcn tokens have to resolve to the same
    // palette the page is painted in, or every primitive arrives light.
    <html lang="en" className={`dark ${geistSans.variable} ${geistMono.variable}`}>
      <body className="antialiased">
        <Script src="https://accounts.google.com/gsi/client" strategy="afterInteractive" />
        <AuthProvider>
          <AuthGate>
            <AccountMenu />
            {children}
          </AuthGate>
        </AuthProvider>
      </body>
    </html>
  );
}
