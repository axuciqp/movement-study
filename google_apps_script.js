/**
 * Google Apps Script — Backend for Movement Perception Experiment.
 *
 * SETUP INSTRUCTIONS:
 *
 * 1. Create a Google Sheet at sheets.google.com
 *
 * 2. Open Extensions > Apps Script
 *
 * 3. Paste this entire file into the editor
 *
 * 4. Click "Deploy" > "New deployment"
 *    - Type: Web app
 *    - Execute as: Me
 *    - Access: Anyone
 *
 * 5. Copy the deployment URL
 *
 * 6. Paste the URL into index.html:
 *    const GOOGLE_SHEET_URL = 'https://script.google.com/macros/s/...';
 *
 * 7. Run doGet() once to initialize the header row in the sheet.
 *    (You can do this by visiting the deployment URL in a browser.)
 *
 * HOW IT WORKS:
 * - The experiment sends a POST request with JSON data for each participant.
 * - This script appends each trial as a row in the active sheet.
 * - The header row is written automatically on first run.
 */

// Sheet name — change if you want a specific tab name
var SHEET_NAME = 'Sheet1';

function doPost(e) {
  try {
    var data = JSON.parse(e.postData.contents);
    var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_NAME);

    // Create sheet if it doesn't exist
    if (!sheet) {
      sheet = SpreadsheetApp.getActiveSpreadsheet().insertSheet(SHEET_NAME);
    }

    // Write header row if sheet is empty
    if (sheet.getLastRow() === 0) {
      sheet.appendRow([
        'participant_id',
        'stimulus_id',
        'trial_order',
        'confident',
        'restrained',
        'open',
        'vulnerable',
        'dominant',
        'character_readability',
        'reaction_time',
        'timestamp'
      ]);
    }

    // Append each trial as a row
    var participantId = data.participant_id;
    var trials = data.trials;
    var timestamp = new Date().toISOString();

    for (var i = 0; i < trials.length; i++) {
      var t = trials[i];
      sheet.appendRow([
        participantId,
        t.stimulus_id,
        t.trial_order,
        t.confident,
        t.restrained,
        t.open,
        t.vulnerable,
        t.dominant,
        t.character_readability,
        t.reaction_time,
        timestamp
      ]);
    }

    return ContentService.createTextOutput(JSON.stringify({ status: 'ok', rows: trials.length }))
      .setMimeType(ContentService.MimeType.JSON);

  } catch (error) {
    return ContentService.createTextOutput(JSON.stringify({ status: 'error', message: error.toString() }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}

/**
 * doGet — visit the URL in a browser to initialize the header row.
 */
function doGet() {
  var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_NAME);
  if (!sheet) {
    sheet = SpreadsheetApp.getActiveSpreadsheet().insertSheet(SHEET_NAME);
  }
  if (sheet.getLastRow() === 0) {
    sheet.appendRow([
      'participant_id', 'stimulus_id', 'trial_order',
      'confident', 'restrained', 'open', 'vulnerable', 'dominant',
      'character_readability', 'reaction_time', 'timestamp'
    ]);
  }
  return ContentService.createTextOutput('Sheet initialized. Ready to collect data.');
}
