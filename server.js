const express = require('express');
const fs = require('fs');
const path = require('path');

const app = express();
const MEMES_DIR = path.join(__dirname, 'memes');

// Serve the frontend and the meme images
app.use(express.static('public'));
app.use('/memes', express.static(MEMES_DIR));

// API: Return a random meme URL for the detected expression
app.get('/api/meme/:expression', (req, res) => {
  const expression = req.params.expression.toLowerCase();
  const folderPath = path.join(MEMES_DIR, expression);

  // Check if the expression folder exists
  if (!fs.existsSync(folderPath)) {
    return res.status(404).json({ error: 'Expression folder not found' });
  }

  // Read all image files in that folder
  const files = fs.readdirSync(folderPath).filter(file =>
    /\.(jpg|jpeg|png|gif|webp)$/i.test(file)
  );

  if (files.length === 0) {
    return res.status(404).json({ error: 'No memes in this folder' });
  }

  // Pick a random meme from the folder
  const randomFile = files[Math.floor(Math.random() * files.length)];
  res.json({
    expression,
    memeUrl: `/memes/${expression}/${encodeURIComponent(randomFile)}`
  });
});

app.listen(3000, () => console.log('Server running at http://localhost:3000'));
