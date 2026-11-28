const video = document.querySelector('#clip');
const dashboard = document.querySelector('#dashboard');
const status = document.querySelector('#status');
const stallList = document.querySelector('#stalls');
const stallTemplate = document.querySelector('#stall-template');
const availableCount = document.querySelector('#available');
const occupiedCount = document.querySelector('#occupied');
const capacityCount = document.querySelector('#capacity');

let samples;
let stalls;
let displayedSample;

function showError(message) {
    dashboard.hidden = true;
    status.hidden = false;
    status.textContent = message;
}

function render() {
    const sample = samples?.findLast(({ timeSec }) => timeSec <= video.currentTime);
    if (!sample || sample === displayedSample || video.error) return;

    const occupied = new Set(sample.occupiedIds);
    for (const [id, stall] of stalls) {
        const isOccupied = occupied.has(id);
        stall.classList.toggle('occupied', isOccupied);
        stall.querySelector('.stall-status').textContent = isOccupied ? 'Occupied' : 'Available';
    }
    occupiedCount.textContent = occupied.size;
    availableCount.textContent = stalls.size - occupied.size;
    displayedSample = sample;
}

async function loadReplay() {
    try {
        const response = await fetch(dashboard.dataset.replayUrl);
        if (!response.ok) throw new Error('Could not load replay data');
        const replay = await response.json();
        const ids = new Set(replay.spotIds);
        if (!ids.size || ids.size !== replay.spotIds.length || replay.samples[0]?.timeSec !== 0 ||
            replay.samples.some(({ timeSec, occupiedIds }, index) =>
                !Number.isFinite(timeSec) || (index > 0 && timeSec <= replay.samples[index - 1].timeSec) ||
                !Array.isArray(occupiedIds) || occupiedIds.some(id => !ids.has(id)))) {
            throw new Error('Invalid replay data');
        }

        stalls = new Map(replay.spotIds.map(id => {
            const stall = stallTemplate.content.firstElementChild.cloneNode(true);
            stall.querySelector('.stall-id').textContent = id;
            stallList.append(stall);
            return [id, stall];
        }));
        samples = replay.samples;
        capacityCount.textContent = stalls.size;
        if (video.error) {
            showError('The parking clip could not be loaded.');
            return;
        }
        render();
        status.hidden = true;
        dashboard.hidden = false;
    } catch {
        showError('Replay data is unavailable.');
    }
}

for (const event of ['loadedmetadata', 'timeupdate', 'seeking', 'seeked']) {
    video.addEventListener(event, render);
}
video.addEventListener('error', () => showError('The parking clip could not be loaded.'));
loadReplay();
