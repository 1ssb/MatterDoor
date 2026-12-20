const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('api', {
  getDefaultDir: () => ipcRenderer.invoke('get-default-dir'),
  selectDirectory: () => ipcRenderer.invoke('select-directory'),
  listImages: (dir) => ipcRenderer.invoke('list-images', dir),
  readImage: (path) => ipcRenderer.invoke('read-image', path),
  saveAnnotations: (dir, data) => ipcRenderer.invoke('save-annotations', dir, data),
  saveProgress: (dir, data) => ipcRenderer.invoke('save-progress', dir, data),
  loadProgress: (dir) => ipcRenderer.invoke('load-progress', dir),
  saveFileDialog: (name) => ipcRenderer.invoke('save-file-dialog', name),
  writeFile: (path, content) => ipcRenderer.invoke('write-file', path, content),
});
