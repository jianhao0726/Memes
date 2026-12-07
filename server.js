const express = require('express');
const fs = require('fs');
const path = require('path');

const app = express();
const PORT = 3000;
const MEMES_DIR = path.join(__dirname, 'memes');
const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.gif', '.webp']);

// Serve frontend and meme images
app.use(express.static(path.join(__dirname, 'public')));
app.use('/memes', express.static(MEMES_DIR));

function getImagesInFolder(folderName) {
  const folderPath = path.join(MEMES_DIR, folderName);
  if (!fs.existsSync(folderPath)) return [];
  return fs
    .readdirSync(folderPath)
    .filter((file) => IMAGE_EXTENSIONS.has(path.extname(file).toLowerCase()));
}

app.get('/api/meme', (req, res) => {
  // Sanitize folder name to prevent path traversal
  const raw = (req.query.expression || 'neutral').toLowerCase();
  const safeName = raw.replace(/[^a-z0-9_-]/g, '') || 'neutral';

  let targetFolder = safeName;
  let images = getImagesInFolder(targetFolder);

  // Fallback to base expression (e.g., "happy_peace" -> "happy") if combo folder is empty
  if (images.length === 0 && safeName.includes('_')) {
    targetFolder = safeName.split('_')[0];
    images = getImagesInFolder(targetFolder);
  }

  // Final fallback to "neutral"
  if (images.length === 0) {
    targetFolder = 'neutral';
    images = getImagesInFolder(targetFolder);
  }

  if (images.length === 0) {
    return res.status(404).json({ error: `No images found in memes/${safeName} or memes/neutral` });
  }

  const randomFile = images[Math.floor(Math.random() * images.length)];
  res.json({
    expression: targetFolder,
    url: `/memes/${targetFolder}/${encodeURIComponent(randomFile)}`
  });
});

app.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}`);
});
