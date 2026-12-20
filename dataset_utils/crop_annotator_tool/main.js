const { app, BrowserWindow, ipcMain, dialog } = require('electron');
const path = require('path');
const fs = require('fs').promises;

function createWindow() {
  const win = new BrowserWindow({
    width: 1400,
    height: 950,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
    }
  });
  win.loadFile('index.html');
}

// IPC handlers for file system access
ipcMain.handle('select-directory', async () => {
  const result = await dialog.showOpenDialog({
    properties: ['openDirectory'],
    title: 'Select image directory (with images/ subfolder or flat PNGs)',
  });
  if (result.canceled) return null;
  return result.filePaths[0];
});

ipcMain.handle('list-images', async (event, dirPath) => {
  // Try images/ subfolder first, then flat
  let imgDir = path.join(dirPath, 'images');
  try {
    await fs.access(imgDir);
  } catch {
    imgDir = dirPath;
  }

  const files = await fs.readdir(imgDir);
  const pngs = files
    .filter(f => /\.png$/i.test(f))
    .sort();

  return { imgDir, files: pngs };
});

ipcMain.handle('read-image', async (event, filePath) => {
  const buf = await fs.readFile(filePath);
  return buf.toString('base64');
});

ipcMain.handle('save-annotations', async (event, dirPath, annotations) => {
  const outPath = path.join(dirPath, 'crop_annotations.json');
  await fs.writeFile(outPath, JSON.stringify(annotations, null, 2));
  return outPath;
});

ipcMain.handle('save-progress', async (event, dirPath, progress) => {
  const outPath = path.join(dirPath, 'annotation_progress.json');
  await fs.writeFile(outPath, JSON.stringify(progress, null, 2));
  return outPath;
});

ipcMain.handle('load-progress', async (event, dirPath) => {
  const p = path.join(dirPath, 'annotation_progress.json');
  try {
    const data = await fs.readFile(p, 'utf8');
    return JSON.parse(data);
  } catch {
    return null;
  }
});

ipcMain.handle('get-default-dir', async () => {
  // Auto-target the final image set
  return path.resolve(__dirname, '..', 'data');
});

ipcMain.handle('save-file-dialog', async (event, defaultName) => {
  const result = await dialog.showSaveDialog({
    defaultPath: defaultName,
    filters: [{ name: 'JSON', extensions: ['json'] }],
  });
  if (result.canceled) return null;
  return result.filePath;
});

ipcMain.handle('write-file', async (event, filePath, content) => {
  await fs.writeFile(filePath, content);
  return filePath;
});

app.whenReady().then(createWindow);

app.on('window-all-closed', () => {
  app.quit();
});
