import type { NextConfig } from "next";

const config: NextConfig = {
  // The shared UI package ships TypeScript source; Next compiles it with the app.
  transpilePackages: ["@copilot/ui"],
};

export default config;
