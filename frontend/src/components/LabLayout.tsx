import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  Cpu,
  FlaskConical,
  KeyRound,
  Layers,
  MessageSquare,
  Settings,
} from "lucide-react";

const NAV_ITEMS = [
  { to: "/", label: "System Overview", icon: Settings },
  { to: "/chat", label: "Main Chat & Commands", icon: MessageSquare },
  { to: "/visualizer", label: "3-Level Visualizer", icon: Activity },
  { to: "/hidden-capability", label: "Hidden Capability", icon: KeyRound },
  { to: "/architecture", label: "Architecture Explorer", icon: Layers },
  { to: "/experiments", label: "Experiment Lab", icon: FlaskConical },
  { to: "/results", label: "Results & Audits", icon: Cpu },
];

export function LabLayout({ children }: { children: ReactNode }) {
  return (
    <div className="lab-shell">
      <aside className="lab-sidebar">
        <div className="lab-brand">
          <h1>AI Inside AI</h1>
          <p>Research Workbench</p>
        </div>
        <nav className="lab-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) => (isActive ? "active" : "")}
            >
              <Icon size={15} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="lab-main">{children}</main>
    </div>
  );
}
