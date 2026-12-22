"""Post templates: which verified facts each needs, how its card looks, and
how its caption reads. Captions come from verified data, never model memory."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from hh.models import Game, Player, Sponsor
from hh.render.brand import BrandConfig

TEMPLATES = {
    #  name               kind      needs
    "match_highlight":   ("reel",    "none"),
    "game_day":          ("graphic", "game"),
    "match_result":      ("graphic", "game"),
    "player_spotlight":  ("graphic", "player"),
    "sponsor_spotlight": ("graphic", "sponsor"),
    "training_day":      ("graphic", "none"),
    "behind_the_scenes": ("graphic", "none"),
    "ticket_promo":      ("graphic", "game"),
}


@dataclass
class Post:
    card: dict            # kwargs for render_card (without background/out)
    caption: str
    must_include: list[str]
    overlay_headline: str = ""
    sponsor_text: str = ""


def local_dt(g: Game) -> datetime:
    return g.starts_at.replace(tzinfo=timezone.utc).astimezone(ZoneInfo(g.timezone))


def game_when(g: Game) -> tuple[str, str]:
    dt = local_dt(g)
    return dt.strftime("%A, %B %-d"), dt.strftime("%-I:%M %p %Z")


def hashtags(brand: BrandConfig, template: str, extra: list[str] | None = None) -> str:
    seen, out = set(), []
    for h in [*brand.default_hashtags, *brand.template_hashtags.get(template, []), *(extra or [])]:
        h = h if h.startswith("#") else f"#{h}"
        if h.lower() not in seen:
            seen.add(h.lower())
            out.append(h)
    return " ".join(out[:15])


def _fmt(brand: BrandConfig, template: str, default: str, **facts) -> str:
    tpl = brand.caption_templates.get(template) or default
    try:
        return tpl.format_map(_Safe(facts))
    except (ValueError, IndexError):
        return default.format_map(_Safe(facts))


class _Safe(dict):
    def __missing__(self, key):  # unknown placeholders stay visible rather than crashing
        return "{" + key + "}"


def build_post(template: str, brand: BrandConfig, *, game: Game | None = None, player: Player | None = None,
               sponsor: Sponsor | None = None, title: str = "", subtitle: str = "", players: list[str] | None = None,
               opponent: str | None = None) -> Post:
    team = brand.team_name
    tags = lambda extra=None: hashtags(brand, template, extra)  # noqa: E731
    if template == "game_day":
        assert game
        day, time_ = game_when(game)
        lines = [f"{day} at {time_}"] + ([game.venue] if game.venue else [])
        tix = f"\nTickets: {game.ticket_url}" if game.ticket_url else ""
        cap = _fmt(brand, template, "GAME DAY! {team} take on {opponent} on {day} at {time}{venue_part}.{tix}\n\n{tags}",
                   team=team, opponent=game.opponent, day=day, time=time_, venue_part=f" at {game.venue}" if game.venue else "",
                   tix=tix, tags=tags())
        must = [game.opponent] + ([game.ticket_url] if game.ticket_url else [])
        return Post(dict(kicker="Game day", headline=f"{team} vs {game.opponent}", subhead=f"{day} - {time_}",
                         lines=[game.venue] if game.venue else [], footer=f"Tickets: see link in bio" if game.ticket_url else ""),
                    cap, must)
    if template == "match_result":
        assert game
        if not game.result:
            raise ValueError("this game has no Result in the schedule Sheet yet")
        cap = _fmt(brand, template, "FINAL: {team} vs {opponent} - {result}.\n\n{tags}", team=team, opponent=game.opponent,
                   result=game.result, tags=tags())
        return Post(dict(kicker="Final", headline=game.result, subhead=f"{team} vs {game.opponent}"), cap, [game.opponent, game.result])
    if template == "ticket_promo":
        assert game
        day, time_ = game_when(game)
        if not game.ticket_url:
            raise ValueError("this game has no Ticket URL in the schedule Sheet")
        cap = _fmt(brand, template, "Get your tickets for {team} vs {opponent} on {day}!\nTickets: {url}\n\n{tags}", team=team,
                   opponent=game.opponent, day=day, url=game.ticket_url, tags=tags())
        return Post(dict(kicker="Tickets", headline=f"vs {game.opponent}", subhead=f"{day} - {time_}",
                         lines=[game.venue] if game.venue else [], footer="Tickets: link in bio"), cap, [game.opponent, game.ticket_url])
    if template == "player_spotlight":
        assert player
        sub = " | ".join(x for x in (f"#{player.number}" if player.number else "", player.position or "") if x)
        mention = f" @{player.instagram_handle}" if player.instagram_handle else ""
        cap = _fmt(brand, template, "Player spotlight: {name}{mention}{sub_part}.\n{bio}\n\n{tags}", name=player.name, mention=mention,
                   sub_part=f" ({sub})" if sub else "", bio=player.bio or "", tags=tags()).replace("\n\n\n", "\n\n")
        return Post(dict(kicker="Player spotlight", headline=player.name, subhead=sub, lines=[player.bio] if player.bio else []),
                    cap, [player.name])
    if template == "sponsor_spotlight":
        assert sponsor
        disc = sponsor.disclosure_text or f"Paid partnership with {sponsor.name} #ad"
        mention = f" @{sponsor.instagram_handle}" if sponsor.instagram_handle else ""
        cap = _fmt(brand, template, "Thank you to our partner {sponsor}{mention}! {title}\n\n{disclosure}\n\n{tags}", sponsor=sponsor.name,
                   mention=mention, title=title, disclosure=disc, tags=tags())
        return Post(dict(kicker="Proud partner", headline=sponsor.name, subhead=title, badge="Paid partnership"),
                    cap, [sponsor.name, disc], sponsor_text=f"Paid partnership with {sponsor.name}")
    if template == "match_highlight":
        who = ", ".join(players or [])
        opp = opponent or (game.opponent if game else "")
        head = title or (f"vs {opp}" if opp else "Match highlight")
        cap = _fmt(brand, template, "{headline}{who_part}\n\n{tags}", headline=head, who_part=f" - {who}" if who else "", tags=tags())
        return Post({}, cap, ([opp] if opp else []) + (players or []), overlay_headline=head)
    # training_day / behind_the_scenes (and any generic template)
    head = title or template.replace("_", " ").title()
    cap = _fmt(brand, template, "{title}\n{subtitle}\n\n{tags}", title=head, subtitle=subtitle, tags=tags()).replace("\n\n\n", "\n\n")
    return Post(dict(kicker=template.replace("_", " "), headline=head, subhead=subtitle), cap, [head], overlay_headline=head)
