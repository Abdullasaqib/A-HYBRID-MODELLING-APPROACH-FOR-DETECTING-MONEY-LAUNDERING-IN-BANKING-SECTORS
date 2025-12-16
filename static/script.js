const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const analyzeBtn = document.getElementById('analyze-btn');
const totalCountEl = document.getElementById('total-count');
const flaggedCountEl = document.getElementById('flagged-count');
const resultsTableBody = document.querySelector('#results-table tbody');

const prevBtn = document.getElementById('prev-btn');
const nextBtn = document.getElementById('next-btn');
const pageInfo = document.getElementById('page-info');
const paginationControls = document.getElementById('pagination-controls');

// Pagination State
let allTransactions = [];
let currentPage = 1;
const pageSize = 50;

// Drag and Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (file.type !== "text/csv" && !file.name.endsWith('.csv')) {
        alert("Please upload a CSV file.");
        return;
    }

    // Show selected file name
    dropZone.querySelector('.drop-text').textContent = `Selected: ${file.name}`;
    analyzeBtn.disabled = false;
    analyzeBtn.onclick = () => uploadAndAnalyze(file);
}

async function uploadAndAnalyze(file) {
    const formData = new FormData();
    formData.append('file', file);

    analyzeBtn.textContent = "Analyzing... (This may take a moment)";
    analyzeBtn.disabled = true;
    resultsTableBody.innerHTML = '<tr><td colspan="6" style="text-align:center;">Processing... Tuning Model...</td></tr>';

    // Reset State
    allTransactions = [];
    currentPage = 1;
    paginationControls.style.display = 'none';

    try {
        const response = await fetch('http://localhost:8000/analyze_file', {
            method: 'POST',
            body: formData
        });

        const responseText = await response.text();

        let data;
        try {
            data = JSON.parse(responseText);
        } catch (e) {
            console.error("Failed to parse JSON:", responseText);
            throw new Error(`Server Error (Invalid JSON): ${responseText.substring(0, 100)}...`);
        }

        if (!response.ok) {
            throw new Error(data.detail || "Analysis failed");
        }

        initDashboard(data);

    } catch (error) {
        alert(`Error: ${error.message}`);
        resultsTableBody.innerHTML = `<tr><td colspan="6" style="color:red; text-align:center;">Error: ${error.message}</td></tr>`;
    } finally {
        analyzeBtn.textContent = "Analyze File";
        analyzeBtn.disabled = false;
    }
}

function initDashboard(data) {
    if (!data) return;

    // Stats
    totalCountEl.textContent = data.total_transactions || 0;
    flaggedCountEl.textContent = data.flagged_count || 0;

    if (!data.flagged_transactions || data.flagged_transactions.length === 0) {
        resultsTableBody.innerHTML = `
            <tr class="empty-row">
                <td colspan="6">No suspicious transactions found.</td>
            </tr>
        `;
        paginationControls.style.display = 'none';
        return;
    }

    // Store Data & Render First Page
    allTransactions = data.flagged_transactions;
    currentPage = 1;

    // Show controls if needed
    if (allTransactions.length > pageSize) {
        paginationControls.style.display = 'flex';
    } else {
        paginationControls.style.display = 'none';
    }

    renderTable();
}

function renderTable() {
    resultsTableBody.innerHTML = '';

    const start = (currentPage - 1) * pageSize;
    const end = start + pageSize;
    const pageData = allTransactions.slice(start, end);

    // Update Info
    const totalPages = Math.ceil(allTransactions.length / pageSize);
    pageInfo.textContent = `Page ${currentPage} of ${totalPages}`;

    prevBtn.disabled = currentPage === 1;
    nextBtn.disabled = currentPage === totalPages;

    pageData.forEach(tx => {
        const row = document.createElement('tr');

        // Robust Field Access
        const amountVal = tx.amount || tx.Amount || 0;
        const amountStr = typeof amountVal === 'number' ? amountVal.toLocaleString() : amountVal;

        const loc = tx.Location || tx.location || 'Unknown';
        const nameOrig = tx.nameOrig || tx.NameOrig || 'N/A';
        const nameDest = tx.nameDest || tx.NameDest || 'N/A';

        row.innerHTML = `
            <td>${nameOrig}</td>
            <td>${nameDest}</td>
            <td>${loc}</td>
            <td>$${amountStr}</td>
            <td>${(tx.confidence * 100).toFixed(1)}%</td>
            <td><span class="status-badge" title="${tx.method}">${tx.status}</span></td>
        `;
        resultsTableBody.appendChild(row);
    });
}

// Pagination Events
prevBtn.addEventListener('click', () => {
    if (currentPage > 1) {
        currentPage--;
        renderTable();
    }
});

nextBtn.addEventListener('click', () => {
    const totalPages = Math.ceil(allTransactions.length / pageSize);
    if (currentPage < totalPages) {
        currentPage++;
        renderTable();
    }
});
