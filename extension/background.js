// background.js - PhishingNet Service Worker

const API_URL = 'https://phishing-detection-api-j1dv.onrender.com/predict';
const CACHE_EXPIRY = 3600000; // 1 hour
const CACHE_PREFIX = 'v4:';   // ignores verdicts cached by the old rules

const BYPASS_MS = 300000;        // "Continue" lasts 5 minutes
const navigations = {};          // tabId -> { id, url } of the latest navigation

// Matched against the HOSTNAME only: exact domain or a real subdomain
const TRUSTED_DOMAINS = [
    'google.com', 'google.co.in', 'gmail.com', 'youtube.com',
    'microsoft.com', 'microsoftonline.com', 'live.com', 'office.com', 'office365.com',
    'microsoft365.com', 'cloud.microsoft', 'outlook.com', 'bing.com', 'azure.com',
    'facebook.com', 'twitter.com', 'x.com', 'instagram.com', 'linkedin.com', 'reddit.com',
    'github.com', 'tiktok.com', 'whatsapp.com', 'telegram.org', 'discord.com', 'twitch.tv',
    'amazon.com', 'amazon.in', 'flipkart.com', 'walmart.com', 'target.com', 'shopify.com',
    'etsy.com', 'ebay.com', 'alibaba.com', 'aliexpress.com',
    'paypal.com', 'hdfcbank.com', 'icicibank.com', 'axisbank.com', 'sbi.co.in', 'kotak.com',
    'yesbank.in', 'idfcfirstbank.com', 'bankofamerica.com', 'chase.com', 'wellsfargo.com',
    'apple.com', 'ibm.com', 'oracle.com', 'adobe.com', 'intel.com', 'nvidia.com', 'amd.com',
    'cisco.com', 'dell.com', 'hp.com', 'salesforce.com',
    'cnn.com', 'bbc.com', 'reuters.com', 'bloomberg.com', 'nytimes.com', 'wsj.com',
    'economictimes.com', 'yahoo.com', 'duckduckgo.com', 'protonmail.com',
    'stackoverflow.com', 'wikipedia.org', 'netflix.com', 'spotify.com'
];

// Anyone can publish pages here, so the parent domain's trust does not apply
const USER_CONTENT_HOSTS = ['sites.google.com', 'docs.google.com', 'forms.office.com'];

const SUSPICIOUS_TLDS = ['tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'club', 'work', 'click', 'link',
    'download', 'review', 'stream', 'loan', 'men', 'party', 'science', 'racing', 'bid', 'win',
    'faith', 'accountant', 'date', 'trade', 'webcam', 'zip', 'mov', 'rest', 'sbs'];

const BRANDS = ['paypal', 'amazon', 'apple', 'microsoft', 'google', 'facebook', 'hdfc', 'icici',
    'sbi', 'axis', 'kotak', 'yesbank', 'flipkart', 'netflix', 'spotify', 'github'];

const SENSITIVE_WORDS = ['login', 'verify', 'secure', 'update', 'confirm', 'password', 'account',
    'signin', 'authenticate', 'validate', 'verification', 'billing', 'payment'];

function matchesDomain(host, domain) {
    return host === domain || host.endsWith('.' + domain);
}

function isTrusted(host) {
    if (USER_CONTENT_HOSTS.some(h => matchesDomain(host, h))) return false;
    return TRUSTED_DOMAINS.some(d => matchesDomain(host, d));
}

function isIPv4(host) {
    return /^(\d{1,3}\.){3}\d{1,3}$/.test(host);
}

function isPrivateHost(host) {
    return host === 'localhost' || host === '[::1]' ||
        (isIPv4(host) && /^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host));
}

function brandInHost(host) {
    const tokens = host.replace(/0/g, 'o').replace(/1/g, 'l').split(/[.-]/);
    return BRANDS.some(b => tokens.some(t => t.startsWith(b) || (b.length >= 6 && t.includes(b))));
}

// Blocks locally only on strong evidence from the host. Everything else goes to the API.
function preCheckUrl(rawUrl) {
    const u = new URL(rawUrl);
    const host = u.hostname.toLowerCase().replace(/\.$/, '');

    // https://google.com@evil.example really opens evil.example
    if (u.username) return { verdict: 'phishing', confidence: 0.95, source: 'userinfo_in_url' };

    if (isPrivateHost(host) || isTrusted(host)) return { verdict: 'legitimate', source: 'trusted' };

    if (isIPv4(host)) return { verdict: 'phishing', confidence: 0.9, source: 'raw_ip_address' };

    const badTld = SUSPICIOUS_TLDS.includes(host.split('.').pop());
    const sensitive = SENSITIVE_WORDS.some(w => host.includes(w));
    const brand = brandInHost(host);

    if (brand && sensitive) return { verdict: 'phishing', confidence: 0.9, source: 'brand_misuse' };
    if (badTld && (brand || sensitive)) return { verdict: 'phishing', confidence: 0.9, source: 'risky_tld_and_keyword' };

    return { verdict: 'uncertain', source: 'uncertain' };
}

async function isBypassed(url) {
    const { bypass = {} } = await chrome.storage.session.get('bypass');
    return Date.now() - (bypass[url] || 0) < BYPASS_MS;
}

async function checkNavigation(tabId, url, id) {
    // A slow answer must not interrupt a page the user has since opened
    const stillThere = () => navigations[tabId] && navigations[tabId].id === id;

    try {
        if (await isBypassed(url)) return;

        const pre = preCheckUrl(url);
        if (pre.verdict === 'legitimate') return;

        if (pre.verdict === 'phishing') {
            redirectToWarning(tabId, url, {
                confidence: pre.confidence,
                details: [`Blocked by local rule: ${pre.source}`]
            });
            return;
        }

        const apiUrl = url.split('#')[0];
        let result = await getFromCache(apiUrl);
        if (!result) {
            result = await checkUrlWithAPI(apiUrl);
            if (result) await saveToCache(apiUrl, result); // never cache failures
        }

        if (!result || !stillThere()) return;
        if (result.verdict === 'phishing') redirectToWarning(tabId, url, result);
        else if (result.verdict === 'suspicious') showCaution(tabId, url, result);

    } catch (error) {
        console.error('❌ Error:', error);
    }
}

const WEB_ONLY = { url: [{ schemes: ['http', 'https'] }] };

chrome.webNavigation.onBeforeNavigate.addListener((details) => {
    if (details.frameId !== 0) return;
    const id = (navigations[details.tabId]?.id || 0) + 1;
    navigations[details.tabId] = { id, url: details.url };
    checkNavigation(details.tabId, details.url, id);
}, WEB_ONLY);

// Fires with the FINAL address, so redirects and shortened links get checked too
chrome.webNavigation.onCommitted.addListener((details) => {
    if (details.frameId !== 0) return;
    const nav = navigations[details.tabId] || { id: 0 };
    if (nav.url === details.url) return; // no redirect, already being checked
    navigations[details.tabId] = { id: nav.id, url: details.url };
    checkNavigation(details.tabId, details.url, nav.id);
}, WEB_ONLY);

async function checkUrlWithAPI(url) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 25000);
    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url }),
            signal: controller.signal
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return await response.json();
    } catch (error) {
        console.warn('API check failed, allowing page:', error.message);
        return null;
    } finally {
        clearTimeout(timeoutId);
    }
}

async function getFromCache(url) {
    const key = CACHE_PREFIX + url;
    const result = await chrome.storage.local.get(key);
    if (result[key] && Date.now() - result[key].timestamp < CACHE_EXPIRY) return result[key].data;
    return null;
}

async function saveToCache(url, data) {
    await chrome.storage.local.set({ [CACHE_PREFIX + url]: { timestamp: Date.now(), data } });
}

function openNotice(page, tabId, url, result) {
    let details = result.details;
    if (!Array.isArray(details) || details.length === 0) {
        details = [result.explanation || 'Suspicious pattern detected'];
    }

    chrome.tabs.update(tabId, {
        url: chrome.runtime.getURL(page) +
            `?url=${encodeURIComponent(url)}` +
            `&confidence=${result.confidence ?? 0.85}` +
            `&details=${encodeURIComponent(JSON.stringify(details))}`
    });
}

const redirectToWarning = (tabId, url, result) => openNotice('warning.html', tabId, url, result);
const showCaution = (tabId, url, result) => openNotice('caution.html', tabId, url, result);

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.action !== 'continueAnyway') return;
    (async () => {
        const { bypass = {} } = await chrome.storage.session.get('bypass');
        bypass[message.url] = Date.now();
        await chrome.storage.session.set({ bypass });
        sendResponse({ ok: true });
    })();
    return true; // keeps the channel open until the bypass is saved
});