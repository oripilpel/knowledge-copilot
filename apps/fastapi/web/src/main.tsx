import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { CopilotApp } from "@copilot/ui";
import "@copilot/ui/styles.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <CopilotApp />
  </StrictMode>,
);
