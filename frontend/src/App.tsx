import { Route, Routes } from "react-router-dom";
import { LabLayout } from "./components/LabLayout";
import { ArchitecturePage } from "./pages/ArchitecturePage";
import { ChatPage } from "./pages/ChatPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { HiddenCapabilityPage } from "./pages/HiddenCapabilityPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ResultsPage } from "./pages/ResultsPage";
import { VisualizerPage } from "./pages/VisualizerPage";

export default function App() {
  return (
    <LabLayout>
      <Routes>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/visualizer" element={<VisualizerPage />} />
        <Route path="/hidden-capability" element={<HiddenCapabilityPage />} />
        <Route path="/architecture" element={<ArchitecturePage />} />
        <Route path="/experiments" element={<ExperimentsPage />} />
        <Route path="/results" element={<ResultsPage />} />
      </Routes>
    </LabLayout>
  );
}
