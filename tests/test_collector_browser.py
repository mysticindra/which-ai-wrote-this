# Browser test for collector.html (needs playwright + chromium). Run from the repo root.
import json, asyncio
from playwright.async_api import async_playwright
URL = "file:///home/claude/which-ai-wrote-this/collector/collector.html"
P = {json.loads(l)["prompt_id"]: json.loads(l) for l in open("data/prompts.jsonl")}
async def fill_session(pg, t, app, label, shown, plan="paid"):
    sel = f'.target[data-t="{t}"]'
    await pg.select_option(f"{sel} .f-app", app); await pg.fill(f"{sel} .f-label", label)
    await pg.fill(f"{sel} .f-shown", shown); await pg.select_option(f"{sel} .f-plan", plan)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width":1400,"height":1000}, accept_downloads=True)
        await ctx.grant_permissions(["clipboard-read","clipboard-write"])
        errs=[]
        pg = await ctx.new_page(); pg.on("pageerror", lambda e: errs.append(str(e)))
        # migration from v1 session
        await pg.goto(URL)
        await pg.evaluate("""localStorage.removeItem('waiwt.session.v2'); localStorage.setItem('waiwt.session.v1', JSON.stringify({app:'Claude.ai',label:'claude-sonnet',shown:'Sonnet 5.5',plan:'paid',coreOnly:true}))""")
        await pg.reload()
        assert await pg.input_value('.target[data-t="A"] .f-label') == "claude-sonnet", "v1 migration"
        await pg.set_input_files("#promptFile", "data/prompts.jsonl")
        # import existing Sonnet data so A=sonnet is all done
        await pg.set_input_files("#importFile", "data/closed/claude-sonnet-5.5__app.jsonl")
        # Session: A = opus, B = neon
        await fill_session(pg, "A", "Claude.ai", "claude-opus-5.5", "Opus 5.5")
        await pg.check("#useB"); await fill_session(pg, "B", "Gemini app", "gemini-4-neon", "Neon")
        for c in await pg.query_selector_all(".rule"): await c.check()
        pid = await pg.get_attribute("#promptText", "data-pid"); assert P[pid]["split"]=="test", "test first"
        print("first prompt split:", P[pid]["split"], "| progress:", await pg.inner_text("#progressText"))
        # only A filled -> must refuse
        await pg.fill('.answer[data-t="A"] textarea', "opus answer " + "w "*50)
        await pg.keyboard.press("Control+Enter")
        assert await pg.get_attribute("#promptText", "data-pid") == pid, "should wait for B"
        await pg.fill('.answer[data-t="B"] textarea', "neon answer " + "x "*50)
        await pg.keyboard.press("Control+Enter"); await pg.wait_for_timeout(300)
        pid2 = await pg.get_attribute("#promptText", "data-pid"); assert pid2 != pid
        clip = await pg.evaluate("navigator.clipboard.readText()")
        assert clip == P[pid2]["prompt"], "auto-copied next prompt"
        print("auto-copy OK; progress:", await pg.inner_text("#progressText"))
        # duplicate-paste warning
        await pg.fill('.answer[data-t="A"] textarea', "same "*40); await pg.fill('.answer[data-t="B"] textarea', "same "*40)
        print("warn:", (await pg.inner_text('.answer[data-t="B"] .warnings'))[:60])
        # second tab saves; first tab must not overwrite it
        pg2 = await ctx.new_page(); await pg2.goto(URL)
        for c in await pg2.query_selector_all(".rule"): await c.check()
        await pg2.uncheck("#useB")
        await pg2.fill('.answer[data-t="A"] textarea', "tab2 answer " + "z "*50)
        p_tab2 = await pg2.get_attribute("#promptText", "data-pid")
        await pg2.keyboard.press("Control+Enter"); await pg2.wait_for_timeout(200)
        assert await pg.get_attribute("#promptText", "data-pid") == p_tab2
        assert await pg.is_disabled('.answer[data-t="A"] textarea'), "A already saved by tab 2"
        await pg.fill('.answer[data-t="B"] textarea', "tab1 b " + "q "*50)
        await pg.keyboard.press("Control+Enter"); await pg.wait_for_timeout(200)
        stored = await pg.evaluate("JSON.parse(localStorage.getItem('waiwt.samples.v1'))")
        labs = {}
        for s in stored: labs[s["model_label"]] = labs.get(s["model_label"],0)+1
        print("stored per label:", labs)
        assert labs == {"claude-sonnet": 150, "claude-opus-5.5": 2, "gemini-4-neon": 2}, labs
        await pg.set_viewport_size({"width":1400,"height":1000})
        await pg.screenshot(path="/tmp/collector2.png", full_page=False)
        print("errors:", errs)
        await b.close()
asyncio.run(main())
