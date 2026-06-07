/**
 * Google Apps Script — Backend for Movement Perception Experiment.
 * Receives form POST submissions (no CORS, no fetch).
 */

var SHEET_NAME = 'Sheet1';

function doPost(e) {
  try {
    var sheet = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEET_NAME);
    if (!sheet) {
      sheet = SpreadsheetApp.getActiveSpreadsheet().insertSheet(SHEET_NAME);
    }

    // Parse form-encoded data: "data={...json...}"
    var raw = e.postData.contents;
    var jsonStr = raw;
    if (raw.indexOf('data=') === 0) {
      jsonStr = raw.substring(5); // strip "data=" prefix
    }
    var data = JSON.parse(jsonStr);

    // Write header if sheet is empty
    if (sheet.getLastRow() === 0) {
      sheet.appendRow([
        'participant_id', 'stimulus_id', 'trial_order',
        'confident', 'restrained', 'open', 'vulnerable', 'dominant',
        'character_readability', 'reaction_time', 'timestamp'
      ]);
    }

    // Append each trial
    var pid = data.participant_id;
    var trials = data.trials;
    var ts = new Date().toISOString();

    for (var i = 0; i < trials.length; i++) {
      var t = trials[i];
      sheet.appendRow([
        pid,
        t.stimulus_id,
        t.trial_order,
        t.confident,
        t.restrained,
        t.open,
        t.vulnerable,
        t.dominant,
        t.character_readability,
        t.reaction_time,
        ts
      ]);
    }

    return ContentService.createTextOutput(JSON.stringify({ status: 'ok', rows: trials.length }))
      .setMimeType(ContentService.MimeType.JSON);

  } catch (error) {
    return ContentService.createTextOutput(JSON.stringify({ status: 'error', message: error.toString() }))
      .setMimeType(ContentService.MimeType.JSON);
  }
}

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
