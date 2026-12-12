import "@/App.css";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "@/components/layout/AppShell";
import AuthorExplorer from "@/views/AuthorExplorer";
import CitationGrowthPrediction from "@/views/CitationGrowthPrediction";
import Ablation from "@/views/Ablation";
import { Toaster } from "@/components/ui/sonner";

function App() {
    return (
        <div className="App">
            <BrowserRouter>
                <Routes>
                    <Route element={<AppShell />}>
                        <Route
                            path="/"
                            element={<Navigate to="/authors" replace />}
                        />
                        <Route path="/authors" element={<AuthorExplorer />} />
                        <Route
                            path="/predictions"
                            element={<CitationGrowthPrediction />}
                        />
                        <Route path="/ablation" element={<Ablation />} />
                        <Route
                            path="*"
                            element={<Navigate to="/authors" replace />}
                        />
                    </Route>
                </Routes>
            </BrowserRouter>
            <Toaster />
        </div>
    );
}

export default App;
