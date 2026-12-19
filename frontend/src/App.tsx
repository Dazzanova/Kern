import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./views/Overview";
import Rollout from "./views/Rollout";
import Monitoring from "./views/Monitoring";
import Incidents from "./views/Incidents";

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/rollout" element={<Rollout />} />
        <Route path="/monitoring" element={<Monitoring />} />
        <Route path="/incidents" element={<Incidents />} />
      </Routes>
    </Layout>
  );
}
