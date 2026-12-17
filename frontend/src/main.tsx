import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.tsx";
import "./index.css";
import { installInteractions } from "./ui";

const root = document.getElementById("root");
if (!root) throw new Error("Root element #root not found");

// turns on press pulse, toggle squash and magnetic buttons across the app
installInteractions();

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
