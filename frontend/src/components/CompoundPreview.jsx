import { useEffect, useRef, useState } from "react";
import SmilesDrawer from "smiles-drawer";
import { SMILES_THEME_DARK, SMILES_THEME_LIGHT } from "../lib/constants";

export function CompoundPreview({ smiles, theme }) {
  const canvasRef = useRef(null);
  const [drawError, setDrawError] = useState(false);

  useEffect(() => {
    const clean = smiles.trim();
    if (!clean || !canvasRef.current) return;
    setDrawError(false);

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);

    const isDark =
      theme === "dark" ||
      (theme === "system" &&
        typeof window !== "undefined" &&
        window.matchMedia("(prefers-color-scheme: dark)").matches);

    try {
      const drawer = new SmilesDrawer.Drawer({
        width: canvas.width,
        height: canvas.height,
        themes: {
          custom: isDark ? SMILES_THEME_DARK : SMILES_THEME_LIGHT,
        },
      });
      SmilesDrawer.parse(
        clean,
        (tree) => {
          drawer.draw(tree, canvas, "custom", false);
        },
        () => {
          setDrawError(true);
        }
      );
    } catch {
      setDrawError(true);
    }
  }, [smiles, theme]);

  if (!smiles.trim()) {
    return (
      <div className="preview-box">
        <span className="preview-placeholder">2D compound structure preview appears here</span>
      </div>
    );
  }

  if (drawError) {
    return (
      <div className="preview-box">
        <span className="preview-placeholder">Can&apos;t draw this SMILES</span>
      </div>
    );
  }

  return (
    <div className="preview-box">
      <canvas ref={canvasRef} width={280} height={168} aria-label="2D chemical structure preview" />
    </div>
  );
}
