import React, { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { Download, RotateCcw, Check, X, ChevronLeft, ChevronRight, FolderOpen } from 'lucide-react';
import './CropAnnotator.css';

const CropAnnotator = () => {
  // ── State ──────────────────────────────────────────────────────
  const [dirPath, setDirPath] = useState(null);
  const [imgDir, setImgDir] = useState(null);
  const [fileList, setFileList] = useState([]);
  const [curIdx, setCurIdx] = useState(0);
  const [curImgSrc, setCurImgSrc] = useState(null);
  const [curImgW, setCurImgW] = useState(0);
  const [curImgH, setCurImgH] = useState(0);
  const [cropArea, setCropArea] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [dragMode, setDragMode] = useState('create');
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  // annotations: { filename: { status: 'accepted'|'rejected'|'pending', crop_xyxy: [x1,y1,x2,y2]|null } }
  const [annotations, setAnnotations] = useState({});
  // Sidebar filter: 'all' | 'pending' | 'accepted' | 'rejected'
  const [sideFilter, setSideFilter] = useState('all');
  // No target cap — accept as many as pass quality review

  // Image cache: filename → base64 data-URL
  const imgCacheRef = useRef({});
  const sidebarRef = useRef(null);
  const [sidebarScroll, setSidebarScroll] = useState(0);
  const ITEM_HEIGHT = 28; // px per sidebar row
  const SIDEBAR_VISIBLE = 60; // render buffer

  const canvasRef = useRef(null);
  const imgRef = useRef(new Image());

  // Refs to avoid stale closures in keyboard/action handlers
  const curIdxRef = useRef(curIdx);
  const fileListRef = useRef(fileList);
  const cropAreaRef = useRef(cropArea);
  const curImgWRef = useRef(curImgW);
  const curImgHRef = useRef(curImgH);
  const dirPathRef = useRef(dirPath);
  const annotationsRef = useRef(annotations);

  useEffect(() => { curIdxRef.current = curIdx; }, [curIdx]);
  useEffect(() => { fileListRef.current = fileList; }, [fileList]);
  useEffect(() => { cropAreaRef.current = cropArea; }, [cropArea]);
  useEffect(() => { curImgWRef.current = curImgW; }, [curImgW]);
  useEffect(() => { curImgHRef.current = curImgH; }, [curImgH]);
  useEffect(() => { dirPathRef.current = dirPath; }, [dirPath]);
  useEffect(() => { annotationsRef.current = annotations; }, [annotations]);

  // ── Load a directory (shared logic) ────────────────────────────
  const loadDirectory = useCallback(async (dir) => {
    if (!dir) return;
    setDirPath(dir);
    const { imgDir: idir, files } = await window.api.listImages(dir);
    setImgDir(idir);
    setFileList(files);

    // Load saved progress
    const progress = await window.api.loadProgress(dir);
    if (progress) {
      setAnnotations(progress);
      // Resume from first un-annotated image
      const firstPending = files.findIndex(f => !progress[f]);
      setCurIdx(firstPending >= 0 ? firstPending : 0);
    } else {
      setAnnotations({});
      setCurIdx(0);
    }
    setCropArea(null);
  }, []);

  // ── Auto-load on startup ───────────────────────────────────────
  useEffect(() => {
    window.api.getDefaultDir().then(dir => loadDirectory(dir));
  }, [loadDirectory]);

  // ── Open Directory (manual override) ───────────────────────────
  const openDirectory = async () => {
    const dir = await window.api.selectDirectory();
    if (!dir) return;
    await loadDirectory(dir);
  };

  // ── Fetch a single image (with cache) ─────────────────────────
  const fetchImage = useCallback(async (fname) => {
    if (!imgDir) return null;
    if (imgCacheRef.current[fname]) return imgCacheRef.current[fname];
    const b64 = await window.api.readImage(imgDir + '/' + fname);
    const src = 'data:image/png;base64,' + b64;
    imgCacheRef.current[fname] = src;
    return src;
  }, [imgDir]);

  // ── Load Current Image ─────────────────────────────────────────
  const loadImage = useCallback(async (idx) => {
    if (!imgDir || !fileList.length) return;
    const fname = fileList[idx];
    const src = await fetchImage(fname);
    if (src) setCurImgSrc(src);

    // Restore existing crop if this image was already annotated
    const ann = annotations[fname];
    if (ann && ann.crop_xyxy) {
      const [x1, y1, x2, y2] = ann.crop_xyxy;
      setCropArea({ x: x1, y: y1, width: x2 - x1, height: y2 - y1 });
    } else {
      setCropArea(null);
    }
  }, [imgDir, fileList, annotations, fetchImage]);

  useEffect(() => {
    if (fileList.length > 0) loadImage(curIdx);
  }, [curIdx, fileList, loadImage]);

  // ── Prefetch adjacent images ───────────────────────────────────
  useEffect(() => {
    if (!imgDir || !fileList.length) return;
    const ahead = [1, 2, 3];
    ahead.forEach(offset => {
      const ni = curIdx + offset;
      if (ni < fileList.length) fetchImage(fileList[ni]);
    });
  }, [curIdx, imgDir, fileList, fetchImage]);

  // ── Auto-scroll sidebar to keep active item visible ───────────
  useEffect(() => {
    if (!sidebarRef.current) return;
    const el = sidebarRef.current;
    const top = curIdx * ITEM_HEIGHT;
    if (top < el.scrollTop || top + ITEM_HEIGHT > el.scrollTop + el.clientHeight) {
      el.scrollTop = Math.max(0, top - el.clientHeight / 2);
    }
  }, [curIdx]);

  // ── Image onload → set natural dims + draw ────────────────────
  useEffect(() => {
    if (!curImgSrc) return;
    const img = imgRef.current;
    img.onload = () => {
      setCurImgW(img.naturalWidth);
      setCurImgH(img.naturalHeight);
    };
    img.src = curImgSrc;
  }, [curImgSrc]);

  // ── Draw ───────────────────────────────────────────────────────
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !curImgW) return;

    canvas.width = curImgW;
    canvas.height = curImgH;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    if (cropArea && cropArea.width > 0 && cropArea.height > 0) {
      ctx.save();
      // Dark overlay
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      // Redraw inside crop
      ctx.drawImage(
        img,
        cropArea.x, cropArea.y, cropArea.width, cropArea.height,
        cropArea.x, cropArea.y, cropArea.width, cropArea.height
      );
      // Border
      ctx.strokeStyle = '#00c6ff';
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(cropArea.x, cropArea.y, cropArea.width, cropArea.height);
      ctx.setLineDash([]);
      // Corner handles
      const hs = 6;
      ctx.fillStyle = '#00c6ff';
      [
        [cropArea.x, cropArea.y],
        [cropArea.x + cropArea.width, cropArea.y],
        [cropArea.x, cropArea.y + cropArea.height],
        [cropArea.x + cropArea.width, cropArea.y + cropArea.height],
      ].forEach(([cx, cy]) => {
        ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
      });
      ctx.restore();
    }
  }, [cropArea, curImgW, curImgH]);

  useEffect(() => { draw(); }, [draw]);

  // ── Mouse → image coords ──────────────────────────────────────
  const getMousePos = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const isInsideCropArea = (pos) => {
    if (!cropArea) return false;
    return (
      pos.x >= cropArea.x &&
      pos.x <= cropArea.x + cropArea.width &&
      pos.y >= cropArea.y &&
      pos.y <= cropArea.y + cropArea.height
    );
  };

  // ── Mouse handlers (same pattern as RGBD cropper) ─────────────
  const handleMouseDown = (e) => {
    if (!curImgW) return;
    const pos = getMousePos(e);

    if (cropArea && isInsideCropArea(pos)) {
      setDragMode('move');
      setIsDragging(true);
      setDragStart({ x: pos.x - cropArea.x, y: pos.y - cropArea.y });
    } else {
      setDragMode('create');
      setIsDragging(true);
      setDragStart(pos);
      setCropArea({ x: pos.x, y: pos.y, width: 0, height: 0 });
    }
  };

  const handleMouseMove = (e) => {
    if (!isDragging || !curImgW) return;
    const pos = getMousePos(e);

    if (dragMode === 'move' && cropArea) {
      const newX = Math.max(0, Math.min(pos.x - dragStart.x, curImgW - cropArea.width));
      const newY = Math.max(0, Math.min(pos.y - dragStart.y, curImgH - cropArea.height));
      setCropArea({ ...cropArea, x: newX, y: newY });
    } else if (dragMode === 'create') {
      setCropArea({
        x: Math.max(0, Math.min(dragStart.x, pos.x)),
        y: Math.max(0, Math.min(dragStart.y, pos.y)),
        width: Math.min(Math.abs(pos.x - dragStart.x), curImgW - Math.max(0, Math.min(dragStart.x, pos.x))),
        height: Math.min(Math.abs(pos.y - dragStart.y), curImgH - Math.max(0, Math.min(dragStart.y, pos.y))),
      });
    }
  };

  const handleMouseUp = () => {
    setIsDragging(false);
    setDragMode('create');
  };

  const handleMouseMoveForCursor = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !curImgW) return;
    if (isDragging) {
      canvas.style.cursor = dragMode === 'move' ? 'move' : 'crosshair';
      return;
    }
    const pos = getMousePos(e);
    canvas.style.cursor = isInsideCropArea(pos) ? 'move' : 'crosshair';
  };

  // ── Actions (use refs to avoid stale closures) ──────────────
  const clearCrop = useCallback(() => {
    setCropArea(null);
    setIsDragging(false);
    setDragMode('create');
  }, []);

  const currentFile = fileList[curIdx] || '';
  const currentAnn = annotations[currentFile];
  const currentStatus = currentAnn ? currentAnn.status : 'pending';

  const doSave = useCallback(async (ann) => {
    const dir = dirPathRef.current;
    if (dir) await window.api.saveProgress(dir, ann);
  }, []);

  const acceptCurrent = useCallback(async () => {
    const crop = cropAreaRef.current;
    const iw = curImgWRef.current;
    const ih = curImgHRef.current;
    const fl = fileListRef.current;
    const idx = curIdxRef.current;
    const file = fl[idx] || '';
    if (!crop || crop.width < 5 || crop.height < 5) return;
    const x1 = Math.round(Math.max(0, crop.x));
    const y1 = Math.round(Math.max(0, crop.y));
    const x2 = Math.round(Math.min(crop.x + crop.width, iw));
    const y2 = Math.round(Math.min(crop.y + crop.height, ih));

    const newAnn = { ...annotationsRef.current, [file]: { status: 'accepted', crop_xyxy: [x1, y1, x2, y2] } };
    annotationsRef.current = newAnn;
    setAnnotations(newAnn);
    doSave(newAnn);
    // Auto-advance
    setCurIdx(prev => (prev < fl.length - 1 ? prev + 1 : prev));
  }, [doSave]);

  const rejectCurrent = useCallback(async () => {
    const fl = fileListRef.current;
    const idx = curIdxRef.current;
    const file = fl[idx] || '';

    const newAnn = { ...annotationsRef.current, [file]: { status: 'rejected', crop_xyxy: null } };
    annotationsRef.current = newAnn;
    setAnnotations(newAnn);
    setCropArea(null);
    doSave(newAnn);
    // Auto-advance
    setCurIdx(prev => (prev < fl.length - 1 ? prev + 1 : prev));
  }, [doSave]);

  const resetCurrent = useCallback(async () => {
    const fl = fileListRef.current;
    const idx = curIdxRef.current;
    const file = fl[idx] || '';

    const newAnn = { ...annotationsRef.current };
    delete newAnn[file];
    annotationsRef.current = newAnn;
    setAnnotations(newAnn);
    setCropArea(null);
    doSave(newAnn);
  }, [doSave]);

  // ── Navigation ─────────────────────────────────────────────────
  const goNext = useCallback(() => {
    setCurIdx(prev => (prev < fileListRef.current.length - 1 ? prev + 1 : prev));
  }, []);
  const goPrev = useCallback(() => {
    setCurIdx(prev => (prev > 0 ? prev - 1 : prev));
  }, []);
  const jumpTo = (i) => { if (i >= 0 && i < fileList.length) setCurIdx(i); };

  // Jump to next/prev pending image
  const goNextPending = useCallback(() => {
    const fl = fileListRef.current;
    const ann = annotationsRef.current;
    const idx = curIdxRef.current;
    for (let i = idx + 1; i < fl.length; i++) {
      if (!ann[fl[i]]) { setCurIdx(i); return; }
    }
    // Wrap around
    for (let i = 0; i < idx; i++) {
      if (!ann[fl[i]]) { setCurIdx(i); return; }
    }
  }, []);

  const goPrevPending = useCallback(() => {
    const fl = fileListRef.current;
    const ann = annotationsRef.current;
    const idx = curIdxRef.current;
    for (let i = idx - 1; i >= 0; i--) {
      if (!ann[fl[i]]) { setCurIdx(i); return; }
    }
  }, []);

  // Filtered file list for sidebar
  const filteredIndices = useMemo(() => {
    if (sideFilter === 'all') return fileList.map((_, i) => i);
    return fileList.reduce((acc, fname, i) => {
      const ann = annotations[fname];
      const status = ann ? ann.status : 'pending';
      if (sideFilter === status || (sideFilter === 'pending' && !ann)) acc.push(i);
      return acc;
    }, []);
  }, [fileList, annotations, sideFilter]);

  // ── Export ─────────────────────────────────────────────────────
  const exportAnnotations = async () => {
    const out = [];
    for (const fname of fileList) {
      const ann = annotations[fname];
      if (!ann || ann.status !== 'accepted' || !ann.crop_xyxy) continue;
      const [x1, y1, x2, y2] = ann.crop_xyxy;
      const stem = fname.replace(/\.png$/i, '');
      // image_id format: buildingId_panoramaHash
      const sep = stem.indexOf('_');
      const buildingId = sep > 0 ? stem.substring(0, sep) : stem;
      const panoramaId = sep > 0 ? stem.substring(sep + 1) : '';
      out.push({
        image_id: stem,
        file: fname,
        building_id: buildingId,
        panorama_id: panoramaId,
        crop_xyxy: [x1, y1, x2, y2],
        crop_xywh: [x1, y1, x2 - x1, y2 - y1],
      });
    }

    if (dirPath) {
      const saved = await window.api.saveAnnotations(dirPath, out);
      alert(`Saved ${out.length} annotations to:\n${saved}`);
    }
  };

  const saveProgress = useCallback(async (silent) => {
    const dir = dirPathRef.current;
    const ann = annotationsRef.current;
    if (dir) {
      const saved = await window.api.saveProgress(dir, ann);
      if (!silent) alert(`Progress saved to:\n${saved}`);
    }
  }, []);

  // ── Keyboard ───────────────────────────────────────────────────
  useEffect(() => {
    const handler = (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.key === 'ArrowRight' || e.key === 'd') goNext();
      else if (e.key === 'ArrowLeft' || e.key === 'a') goPrev();
      else if (e.key === 'c' || e.key === 'C') clearCrop();
      else if (e.key === 'Enter') acceptCurrent();
      else if (e.key === 'r' || e.key === 'R') rejectCurrent();
      else if (e.key === 'Backspace') resetCurrent();
      else if (e.key === 'n' || e.key === 'N') goNextPending();
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [goNext, goPrev, clearCrop, acceptCurrent, rejectCurrent, resetCurrent, goNextPending]);

  // ── Stats ──────────────────────────────────────────────────────
  const acceptedCount = Object.values(annotations).filter(a => a.status === 'accepted').length;
  const rejectedCount = Object.values(annotations).filter(a => a.status === 'rejected').length;
  const pendingCount = fileList.length - acceptedCount - rejectedCount;
  const progressPct = fileList.length > 0 ? ((acceptedCount + rejectedCount) / fileList.length * 100) : 0;
  // Unique buildings in accepted set
  const acceptedBuildings = useMemo(() => {
    const bldgs = new Set();
    for (const fname of fileList) {
      const ann = annotations[fname];
      if (ann && ann.status === 'accepted') {
        const sep = fname.indexOf('_');
        bldgs.add(sep > 0 ? fname.substring(0, sep) : fname);
      }
    }
    return bldgs.size;
  }, [fileList, annotations]);

  // ── Crop info ──────────────────────────────────────────────────
  let cropInfoText = '—';
  if (cropArea && cropArea.width > 2 && cropArea.height > 2) {
    const x1 = Math.round(cropArea.x);
    const y1 = Math.round(cropArea.y);
    const x2 = Math.round(cropArea.x + cropArea.width);
    const y2 = Math.round(cropArea.y + cropArea.height);
    cropInfoText = `[${x1}, ${y1}, ${x2}, ${y2}]  (${x2 - x1}×${y2 - y1})`;
  }

  // ═══════════════════════════════════════════════════════════════
  // RENDER
  // ═══════════════════════════════════════════════════════════════
  return (
    <div className="annotator-root">
      {/* Top Bar */}
      <div className="topbar">
        <h1>Crop Annotator</h1>
        <span className="info">
          {fileList.length > 0
            ? `${curIdx + 1}/${fileList.length} — ${currentFile} (${curImgW}×${curImgH})`
            : 'No images loaded'}
        </span>
      </div>

      {/* Toolbar */}
      <div className="toolbar">
        <button onClick={openDirectory}><FolderOpen size={14} /> Open Folder</button>
        <div className="sep" />
        <button onClick={goPrev} disabled={curIdx === 0}><ChevronLeft size={14} /> Prev</button>
        <button onClick={goNext} disabled={curIdx >= fileList.length - 1}>Next <ChevronRight size={14} /></button>
        <div className="sep" />
        <button className="accept" onClick={acceptCurrent} disabled={!cropArea || cropArea.width < 5}>
          <Check size={14} /> Accept
        </button>
        <button className="reject" onClick={rejectCurrent}>
          <X size={14} /> Reject
        </button>
        <button className="reset" onClick={resetCurrent}>
          <RotateCcw size={14} /> Reset
        </button>
        <button onClick={clearCrop} disabled={!cropArea}>
          Clear Crop
        </button>
        <div className="sep" />
        <button className="export" onClick={exportAnnotations} disabled={acceptedCount === 0}>
          <Download size={14} /> Export ({acceptedCount})
        </button>
        <button onClick={() => saveProgress(false)} disabled={!dirPath}>
          Save Progress
        </button>
        <div className="sep" />
        <span className="counter">
          ✅ {acceptedCount} accepted &nbsp; ❌ {rejectedCount} &nbsp; ⏳ {pendingCount} &nbsp; 🏢 {acceptedBuildings}
        </span>
        <span className={`status-badge ${currentStatus}`}>{currentStatus}</span>
      </div>

      {/* Progress Bar */}
      <div className="progress-bar">
        <div className="fill" style={{ width: progressPct + '%' }} />
      </div>

      {/* Main Area */}
      <div className="main-area">
        {/* Virtualized Sidebar */}
        <div className="sidebar-container">
          <div className="sidebar-filters">
            {['all', 'pending', 'accepted', 'rejected'].map(f => (
              <button
                key={f}
                className={`filter-btn ${sideFilter === f ? 'active' : ''}`}
                onClick={() => setSideFilter(f)}
              >
                {f === 'all' ? `All (${fileList.length})` :
                  f === 'pending' ? `⏳ ${pendingCount}` :
                    f === 'accepted' ? `✅ ${acceptedCount}` :
                      `❌ ${rejectedCount}`}
              </button>
            ))}
          </div>
          <div
            className="sidebar"
            ref={sidebarRef}
            onScroll={(e) => setSidebarScroll(e.target.scrollTop)}
          >
            <div style={{ height: filteredIndices.length * ITEM_HEIGHT, position: 'relative' }}>
              {useMemo(() => {
                const startVis = Math.max(0, Math.floor(sidebarScroll / ITEM_HEIGHT) - 10);
                const endVis = Math.min(filteredIndices.length, startVis + SIDEBAR_VISIBLE);
                const items = [];
                for (let vi = startVis; vi < endVis; vi++) {
                  const i = filteredIndices[vi]; // real index in fileList
                  const fname = fileList[i];
                  const ann = annotations[fname];
                  const status = ann ? ann.status : 'pending';
                  items.push(
                    <div
                      key={fname}
                      className={`thumb ${i === curIdx ? 'active' : ''} ${status}`}
                      style={{ position: 'absolute', top: vi * ITEM_HEIGHT, height: ITEM_HEIGHT, left: 0, right: 0 }}
                      onClick={() => jumpTo(i)}
                    >
                      <span className={`dot ${ann ? status : 'none'}`} />
                      <span className="thumb-name">{i + 1}. {fname.substring(0, 30)}</span>
                    </div>
                  );
                }
                return items;
              }, [sidebarScroll, filteredIndices, fileList, annotations, curIdx])}
            </div>
          </div>
        </div>

        {/* Canvas */}
        <div className="canvas-area">
          {fileList.length === 0 ? (
            <div className="placeholder">
              <div>No images loaded</div>
              <button onClick={openDirectory}>Open Image Folder</button>
            </div>
          ) : (
            <>
              <canvas
                ref={canvasRef}
                style={{ display: curImgSrc ? 'block' : 'none' }}
                onMouseDown={handleMouseDown}
                onMouseMove={(e) => { handleMouseMove(e); handleMouseMoveForCursor(e); }}
                onMouseUp={handleMouseUp}
                onMouseLeave={handleMouseUp}
              />
              <div className="crop-info">
                xyxy: <span className="xyxy">{cropInfoText}</span>
              </div>
              <div className="help-bar">
                <kbd>←</kbd><kbd>→</kbd> navigate &nbsp;|&nbsp;
                <kbd>N</kbd> next pending &nbsp;|&nbsp;
                Draw crop → <kbd>Enter</kbd> accept &nbsp;|&nbsp;
                <kbd>R</kbd> reject &nbsp;|&nbsp;
                <kbd>C</kbd> clear crop &nbsp;|&nbsp;
                <kbd>Backspace</kbd> reset
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default CropAnnotator;
