import React from 'react';
import { createRoot } from 'react-dom/client';
import CropAnnotator from './src/CropAnnotator';

document.addEventListener('DOMContentLoaded', () => {
  const container = document.getElementById('root');
  const root = createRoot(container);
  root.render(
    <React.StrictMode>
      <CropAnnotator />
    </React.StrictMode>
  );
});
